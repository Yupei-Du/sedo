"""Prepare, train, and evaluate Qwen3-0.6B GRPO on fresh shallow-OOD problems."""
import argparse
import gzip
import json
from pathlib import Path
import os


from reasoning.continued_training.evaluate import TEST_BINS, evaluate_pair
from reasoning.continued_training.pool import checkpoint
from reasoning.store import records, write_records
from reasoning.tasks import TASKS, maze

CONTEXT_AND_COMPLETION = {"maze": (8192, 6144), "quickselect": (8192, 7168), "gsm": (4096, 1536)}


def reward(completions, target, task, **kwargs):
    """GSM value, Quickselect value + array, Maze valid + shortest-path bonus."""
    rewards = []
    for completion, target_json, task_name in zip(completions, target, task):
        row = json.loads(target_json)
        if task_name == "maze":
            path = maze.parse_path(completion)
            valid = maze.valid_path(row["problem"], path)
            value = valid + 0.5 * (valid and len(path) == len(row["answer"]))
        else:
            field = "strict_correct" if task_name == "quickselect" else "correct"
            value = TASKS[task_name].score(row, completion)[field]
        rewards.append(float(value))
    return rewards


def prompt_rows(task, pool, steps):
    total = 0
    for row in records(pool):
        if total == steps * 16:
            break
        target = {"answer": row["answer"]}
        if task == "maze":
            target["problem"] = row["problem"]
        yield dict(id=row["id"], task=task, prompt=TASKS[task].render(row)[0],
                   horizon=row["horizon"], target=json.dumps(target, separators=(",", ":")))
        total += 1
    if total != steps * 16:
        raise ValueError(f"Need {steps * 16} prompts for {steps} optimizer updates, found {total}")


def train_config(task, start, data, output, steps, gpus):
    if gpus < 1 or 128 % gpus:
        raise ValueError("GPU count must divide the 128 completions per update")
    context, completion = CONTEXT_AND_COMPLETION[task]
    return dict(
        seed=42,
        model=dict(name_or_path=str(start)),
        data=dict(train_jsonl=str(data)),
        reward=dict(name="continued_reasoning"),
        experiment=dict(global_batch_size=128, world_size=gpus),
        train=dict(
            algorithm="grpo", loss_type="grpo", output_dir=str(output), max_steps=steps,
            per_device_train_batch_size=1, gradient_accumulation_steps=128 // gpus,
            generation_batch_size=128, num_generations=8, num_iterations=1, shuffle_dataset=True,
            learning_rate=2e-6, warmup_steps=50, lr_scheduler_type="constant_with_warmup",
            optim="adamw_torch", weight_decay=0.03, adam_beta1=0.9, adam_beta2=0.98,
            adam_epsilon=1e-6, max_grad_norm=1.0, beta=0.0,
            temperature=1.0, top_p=1.0, top_k=0, max_completion_length=completion,
            use_vllm=True, vllm_mode="colocate", vllm_tensor_parallel_size=1,
            vllm_gpu_memory_utilization=0.4, vllm_max_model_length=context,
            bf16=True, fp16=False, logging_steps=1, save_steps=250, save_total_limit=2,
            report_to="none", remove_unused_columns=False,
            model_init_kwargs=dict(dtype="bfloat16", attn_implementation="flash_attention_2"),
        ),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["prepare", "train", "evaluate"])
    parser.add_argument("--root", type=Path, required=True, help="Main release_data directory")
    parser.add_argument("--work", type=Path, required=True, help="Output directory in scratch")
    parser.add_argument("--task", choices=TEST_BINS, required=True)
    parser.add_argument("--method", choices=["full", "sedo"], default="full")
    parser.add_argument("--pool", type=Path, help="Canonical rows written by pool.py")
    parser.add_argument("--gpus", type=int, default=1)
    parser.add_argument("--steps", type=int, default=2000)
    parser.add_argument("--batch-size", type=int, default=128, help="Questions per evaluation batch")
    args = parser.parse_args()
    folder = args.work.resolve() / args.task
    start = checkpoint(args.root.resolve(), args.task, args.method)
    data = folder / "prompts.jsonl.gz"
    run = folder / args.method
    if args.stage == "prepare":
        if args.pool is None:
            parser.error("prepare needs --pool")
        write_records(data, prompt_rows(args.task, args.pool, args.steps))
    elif args.stage == "train":
        with gzip.open(data, "rt") as stream:
            if sum(1 for _ in stream) != 16 * args.steps:
                parser.error("prompt count must equal 16 × --steps")
        config = train_config(args.task, start, data, run / "model", args.steps, args.gpus)
        run.mkdir(parents=True, exist_ok=True)
        from datasets import Dataset
        from transformers import AutoTokenizer, set_seed
        from transformers.trainer_utils import get_last_checkpoint
        from reasoning.evaluate import configure_vllm_devices
        from reasoning.store import write_json

        if int(os.environ.get("WORLD_SIZE", "1")) != args.gpus:
            parser.error("--gpus must match the number of processes started by torchrun")
        configure_vllm_devices()
        os.environ.setdefault("VLLM_USE_DEEP_GEMM", "0")
        os.environ.setdefault("VLLM_ATTENTION_BACKEND", "FLASH_ATTN")
        os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")
        from trl import GRPOConfig, GRPOTrainer

        set_seed(config["seed"])
        tokenizer = AutoTokenizer.from_pretrained(start)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        tokenizer.padding_side = "left"
        options = dict(config["train"])
        options.pop("algorithm")
        destination = Path(options["output_dir"])
        training = GRPOConfig(seed=config["seed"], **options)
        trainer = GRPOTrainer(model=str(start), args=training, reward_funcs=reward,
                              train_dataset=Dataset.from_list(list(records(data))), processing_class=tokenizer)
        previous = get_last_checkpoint(str(destination)) if destination.is_dir() else None
        trainer.train(resume_from_checkpoint=previous)
        trainer.save_model(str(destination))
        if trainer.is_world_process_zero():
            tokenizer.save_pretrained(destination)
            write_json(destination / "training_complete.json", {"max_steps": trainer.state.global_step})
    else:
        evaluate_pair(args.task, args.root, run / "evaluation", start, run / "model", args.steps, args.batch_size)


if __name__ == "__main__":
    main()
