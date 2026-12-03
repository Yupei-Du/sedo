"""One Fabric loop; the data stream and target-token normalization stay explicit."""

import argparse
import json
import math
import random
import shutil
import time
from pathlib import Path

import numpy as np
import torch
from lightning.fabric import Fabric
from lightning.fabric.plugins.io import TorchCheckpointIO
from lightning.fabric.strategies import DDPStrategy
from transformers import AutoModelForCausalLM, AutoTokenizer

from .model import BACKEND, check_model, logits_and_loss, make_attention_mask
from .packing import ViewStore, next_update
from .prepare import prepare_run_order
from .store import read_json, write_json
from .views import collate_packs


class RecoveryCheckpointIO(TorchCheckpointIO):
    def save_checkpoint(self, checkpoint, path, storage_options=None):
        # save_recovery already writes into .writing and renames after completion.
        torch.save(checkpoint, path)


def warmup_cosine_lr_ratio(update, warmup_steps, total_steps, min_lr_ratio):
    if update < warmup_steps:
        return (update + 1) / warmup_steps
    progress = min(
        1.0, (update - warmup_steps + 1) / max(1, total_steps - warmup_steps)
    )
    return min_lr_ratio + (1 - min_lr_ratio) * (1 + math.cos(math.pi * progress)) / 2


def warmup_stable_cosine_decay_lr_ratio(
    update, warmup_steps, total_steps, min_lr_ratio, decay_steps
):
    if not 0 < decay_steps <= total_steps - warmup_steps:
        raise ValueError("decay_steps must be positive and fit after warmup")
    if update < warmup_steps:
        return (update + 1) / warmup_steps
    decay_start = total_steps - decay_steps
    if update < decay_start:
        return 1.0
    progress = min(1.0, (update - decay_start + 1) / decay_steps)
    return min_lr_ratio + (1 - min_lr_ratio) * (1 + math.cos(math.pi * progress)) / 2


def rng_state():
    return dict(
        python=random.getstate(),
        numpy=np.random.get_state(),
        torch=torch.get_rng_state(),
        cuda=torch.cuda.get_rng_state() if torch.cuda.is_available() else None,
    )


def restore_rng(state):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    if state["cuda"] is not None:
        torch.cuda.set_rng_state(state["cuda"])


def snapshot(fabric, raw_model, tokenizer, output, step):
    if fabric.is_global_zero:
        final = output / "snapshots" / f"step-{step:06d}"
        if not (final / "complete.json").exists():
            temporary = final.with_name(final.name + ".writing")
            temporary.mkdir(parents=True, exist_ok=True)
            raw_model.save_pretrained(temporary)
            tokenizer.save_pretrained(temporary)
            write_json(temporary / "complete.json", dict(step=step))
            temporary.rename(final)
    fabric.barrier()


def save_recovery(fabric, model, optimizer, scheduler, state, output):
    all_rng = [rng_state()]
    if fabric.world_size > 1:
        all_rng = [None] * fabric.world_size
        torch.distributed.all_gather_object(all_rng, rng_state())
    target = output / "recovery" / f"step-{state['step']:06d}"
    temporary = target.with_name(target.name + ".writing")
    if fabric.is_global_zero:
        temporary.mkdir(parents=True, exist_ok=True)
    fabric.barrier()
    fabric.save(
        temporary / "state.pt",
        dict(
            model=model,
            optimizer=optimizer,
            scheduler=scheduler.state_dict(),
            rng=all_rng,
            **state,
        ),
    )
    fabric.barrier()
    if fabric.is_global_zero:
        write_json(
            temporary / "complete.json",
            dict(step=state["step"], cursor=state["cursor"]),
        )
        temporary.rename(target)
        complete = completed_recoveries(output)
        for old in complete[:-2]:
            shutil.rmtree(old)
    fabric.barrier()


def completed_recoveries(output):
    return sorted(
        p
        for p in (output / "recovery").glob("step-*")
        if (p / "complete.json").is_file() and not p.name.endswith(".writing")
    )


def start_wandb(config, output):
    if not config.get("wandb_project"):
        return None
    import wandb

    id_path = output / "wandb_train_id.json"
    if not id_path.exists():
        write_json(id_path, {"id": wandb.util.generate_id()})
    run = wandb.init(
        project=config["wandb_project"],
        name=config["wandb_name"],
        group=config["wandb_group"],
        id=read_json(id_path)["id"],
        resume="allow",
        dir=str(output),
        config=config,
    )
    run.define_metric("train_step")
    run.define_metric("train/*", step_metric="train_step")
    return run


def log_wandb(run, metrics):
    step = metrics["step"]
    if run is not None and step % 10 == 0 and step > run.summary.get("train_step", 0):
        run.log(
            {
                "train_step": step,
                **{
                    f"train/{key}": value
                    for key, value in metrics.items()
                    if key != "step"
                },
            }
        )


def run(config, *, stop_after=None):
    devices = int(config.get("devices", 1))
    strategy = DDPStrategy(find_unused_parameters=False) if devices > 1 else "auto"
    fabric = Fabric(
        accelerator=config.get("accelerator", "cuda"),
        devices=devices,
        precision=config.get("precision", "bf16-mixed"),
        strategy=strategy,
        plugins=[RecoveryCheckpointIO()],
    )
    fabric.launch()
    fabric.seed_everything(config["seed"])
    output = Path(config["output_dir"])
    if fabric.is_global_zero:
        prepare_run_order(config)
    fabric.barrier()
    store = ViewStore(
        config["data_root"],
        config["task"],
        config["tokenizer_key"],
        config["method"],
        config["views"],
        config["step_group_size"],
        order_path=config.get("order_path", output / "order.npy"),
        probability=config["probability"],
    )
    tokenizer_path = (
        Path(config["data_root"])
        / "cache"
        / config["task"]
        / "tokens"
        / config["tokenizer_key"]
        / "tokenizer"
    )
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_path)
    # FP32 weights and AdamW states; Fabric autocasts model compute to BF16.
    raw = AutoModelForCausalLM.from_pretrained(
        config["model"], dtype=torch.float32, attn_implementation=BACKEND
    )
    check_model(raw)
    if config.get("gradient_checkpointing", True):
        raw.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False}
        )
    optimizer = torch.optim.AdamW(
        raw.parameters(),
        lr=config["learning_rate"],
        betas=tuple(config["betas"]),
        eps=config["epsilon"],
        weight_decay=config["weight_decay"],
    )
    lr_schedule = config.get("lr_schedule", "warmup_cosine")
    if lr_schedule == "warmup_cosine":
        lr_lambda = lambda update: warmup_cosine_lr_ratio(
            update, config["warmup_steps"], config["max_steps"], config["min_lr_ratio"]
        )
    elif lr_schedule == "warmup_stable_cosine_decay":
        lr_lambda = lambda update: warmup_stable_cosine_decay_lr_ratio(
            update,
            config["warmup_steps"],
            config["max_steps"],
            config["min_lr_ratio"],
            config["decay_steps"],
        )
    else:
        raise ValueError(f"unknown lr_schedule: {lr_schedule}")
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    model, optimizer = fabric.setup(raw, optimizer)
    state = dict(
        step=0,
        cursor=0,
        seen_rows=[],
        input_tokens=0,
        target_tokens=0,
        exposures=0,
        config=config,
    )
    complete = completed_recoveries(output)
    if complete:
        # These are our own recovery files, including Python/NumPy RNG state.
        restored = fabric.load(
            complete[-1] / "state.pt",
            dict(model=model, optimizer=optimizer),
            weights_only=False,
        )
        layout_keys = {
            "output_dir",
            "devices",
            "microbatch",
            "accelerator",
            "attention",
        }
        for key in config.keys() - layout_keys:
            if restored["config"][key] != config[key]:
                raise ValueError(f"resume changed {key}")
        scheduler.load_state_dict(restored.pop("scheduler"))
        states = restored.pop("rng")
        restore_rng(states[fabric.global_rank % len(states)])
        state.update(restored)
        state["config"] = config
    if fabric.is_global_zero:
        output.mkdir(parents=True, exist_ok=True)
        write_json(output / "config.json", config)
    fabric.barrier()

    wandb_run = start_wandb(config, output) if fabric.is_global_zero else None
    seen = set(state["seen_rows"])
    global_batch = config["global_batch"]
    microbatch_size = config["microbatch"]
    if global_batch % (fabric.world_size * microbatch_size):
        raise ValueError("world size × microbatch must divide global pack batch")
    stop = min(config["max_steps"], stop_after or config["max_steps"])
    while state["step"] < stop:
        started = time.monotonic()
        references, next_cursor = next_update(
            store, state["cursor"], config["capacity"], global_batch
        )
        local_references = references[fabric.global_rank :: fabric.world_size]
        local_packs = [store.assemble(refs) for refs in local_references]
        cpu_microbatches = [
            collate_packs(local_packs[i : i + microbatch_size], tokenizer.pad_token_id)
            for i in range(0, len(local_packs), microbatch_size)
        ]
        denominator = torch.tensor(
            sum(len(cpu_microbatch.targets) for cpu_microbatch in cpu_microbatches),
            device=fabric.device,
            dtype=torch.long,
        )
        denominator = fabric.all_reduce(denominator, reduce_op="sum")
        assembly_seconds = time.monotonic() - started
        optimizer.zero_grad(set_to_none=True)
        total_loss = torch.zeros((), device=fabric.device)
        model.train()
        for index, cpu_microbatch in enumerate(cpu_microbatches):
            microbatch = cpu_microbatch.to(fabric.device)
            attention_mask = {
                "full_attention": make_attention_mask(microbatch, config["attention"])
            }
            if raw.config.model_type == "gemma3_text":
                attention_mask["sliding_attention"] = make_attention_mask(
                    microbatch, config["attention"], raw.config.sliding_window
                )
            with fabric.no_backward_sync(
                model, enabled=index + 1 < len(cpu_microbatches)
            ):
                logits, loss_sum = logits_and_loss(
                    model, microbatch, attention_mask, config["attention"]
                )
                fabric.backward(loss_sum * fabric.world_size / denominator)
            total_loss += loss_sum.detach()
            del logits, loss_sum, attention_mask, microbatch
        norm = fabric.clip_gradients(
            model, optimizer, max_norm=config["max_grad_norm"], error_if_nonfinite=True
        )
        lr = optimizer.param_groups[0]["lr"]
        optimizer.step()
        scheduler.step()
        loss = fabric.all_reduce(total_loss, reduce_op="sum") / denominator
        flat_refs = [ref for pack_refs in references for ref in pack_refs]
        seen.update(ref.row for ref in flat_refs)
        state.update(
            step=state["step"] + 1,
            cursor=next_cursor,
            input_tokens=state["input_tokens"] + sum(ref.length for ref in flat_refs),
            target_tokens=state["target_tokens"] + int(denominator),
            exposures=state["exposures"] + len(flat_refs),
        )
        if fabric.is_global_zero:
            metrics = dict(
                step=state["step"],
                cursor=next_cursor,
                loss=float(loss),
                lr=lr,
                grad_norm=float(norm),
                seconds=time.monotonic() - started,
                assembly_seconds=assembly_seconds,
                unique_sources=len(seen),
                exposures=state["exposures"],
                input_tokens=state["input_tokens"],
                target_tokens=state["target_tokens"],
                utilization=sum(ref.length for ref in flat_refs)
                / (global_batch * config["capacity"]),
            )
            with (output / "metrics.jsonl").open("a") as stream:
                stream.write(json.dumps(metrics) + "\n")
            log_wandb(wandb_run, metrics)
            if state["step"] <= 5 or state["step"] % 10 == 0:
                print(json.dumps(metrics), flush=True)
        if state["step"] in config["snapshot_steps"]:
            snapshot(fabric, raw, tokenizer, output, state["step"])
        if state["step"] % config["recovery_every"] == 0 or state["step"] == stop:
            state["seen_rows"] = sorted(seen)
            save_recovery(fabric, model, optimizer, scheduler, state, output)
    if state["step"] == config["max_steps"] and fabric.is_global_zero:
        write_json(
            output / "complete.json", dict(step=state["step"], cursor=state["cursor"])
        )

    if wandb_run is not None:
        wandb_run.finish()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--stop-after", type=int)
    args = parser.parse_args()
    run(read_json(args.config), stop_after=args.stop_after)


if __name__ == "__main__":
    main()
