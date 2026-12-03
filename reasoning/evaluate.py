"""Batched greedy or ordered sampling, with task-local scoring."""

import argparse
import time
import json
import os
import subprocess
import sys
from pathlib import Path
from .config import PAPER_BINS, TASKS as SETTINGS, split_path
from .store import records, read_json, write_json
from .tasks import TASKS


def cuda_device_uuids():
    """Query CUDA device identities without creating a compute context."""
    import ctypes
    import uuid

    cuda = ctypes.CDLL("libcuda.so.1")

    def check(result):
        if result != 0:
            raise RuntimeError(f"CUDA device query failed: error {result}")

    check(cuda.cuInit(0))
    count = ctypes.c_int()
    check(cuda.cuDeviceGetCount(ctypes.byref(count)))
    device_uuids = []
    for index in range(count.value):
        device = ctypes.c_int()
        check(cuda.cuDeviceGet(ctypes.byref(device), index))
        device_uuid = (ctypes.c_ubyte * 16)()
        check(cuda.cuDeviceGetUuid(ctypes.byref(device_uuid), device))
        device_uuids.append("GPU-" + str(uuid.UUID(bytes=bytes(device_uuid))))
    return device_uuids


def configure_vllm_devices():
    """Convert assigned GPU UUIDs to verified indices before importing vLLM."""
    visible_devices = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    if not visible_devices.startswith("GPU-"):
        return

    gpu_table = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=index,uuid", "--format=csv,noheader"],
        text=True,
        timeout=30,
    )
    gpu_rows = [line.strip().split(", ") for line in gpu_table.splitlines()]
    device_indices, expected_uuids = [], []
    for assigned_uuid in visible_devices.split(","):
        matches = [
            (index, device_uuid)
            for index, device_uuid in gpu_rows
            if device_uuid.startswith(assigned_uuid.strip())
        ]
        if len(matches) != 1:
            raise ValueError(f"Cannot uniquely map assigned GPU: {assigned_uuid}")
        index, device_uuid = matches[0]
        device_indices.append(index)
        expected_uuids.append(device_uuid)

    environment = os.environ.copy()
    environment["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    environment["CUDA_VISIBLE_DEVICES"] = ",".join(device_indices)
    # A fresh process reads the candidate setting; the parent has not initialized CUDA.
    actual_uuids = json.loads(
        subprocess.check_output(
            [
                sys.executable,
                "-c",
                "import json; from reasoning.evaluate import cuda_device_uuids; "
                "print(json.dumps(cuda_device_uuids()))",
            ],
            env=environment,
            text=True,
            timeout=30,
        )
    )
    if actual_uuids != expected_uuids:
        raise RuntimeError(
            f"GPU mapping mismatch: assigned {expected_uuids}, selected {actual_uuids}"
        )
    os.environ["CUDA_DEVICE_ORDER"] = environment["CUDA_DEVICE_ORDER"]
    os.environ["CUDA_VISIBLE_DEVICES"] = environment["CUDA_VISIBLE_DEVICES"]
    print(
        f"vLLM GPU mapping: {visible_devices} -> {environment['CUDA_VISIBLE_DEVICES']}",
        flush=True,
    )


def summarize(rows, bins, samples=16, *, strict=False):
    ids = [r["id"] for r in rows]
    if len(set(ids)) != len(ids):
        raise ValueError("duplicate evaluation question IDs")
    for row in rows:
        if "samples" in row and [s["index"] for s in row["samples"]] != list(
            range(samples)
        ):
            raise ValueError("incomplete or reordered sample indices")
        if sum(lo <= row["horizon"] < hi for lo, hi in bins) != 1:
            raise ValueError("each evaluation question must belong to exactly one bin")

    has_greedy = bool(rows) and "greedy" in rows[0]
    has_samples = bool(rows) and "samples" in rows[0]
    sample_counts = sorted({k for k in (8, 16, samples) if 0 < k <= samples})

    def aggregate(items):
        n = len(items)
        result = dict(count=n)
        for field in (["correct", "strict_correct"] if strict else ["correct"]):
            prefix = "strict_" if field == "strict_correct" else ""
            if has_greedy:
                result[prefix + "at1"] = (
                    sum(row["greedy"][field] for row in items) / n if n else None
                )
            if has_samples:
                for count in sample_counts:
                    metric = "sample_at1" if count == 1 else f"at{count}"
                    result[prefix + metric] = (
                        sum(
                            any(answer[field] for answer in row["samples"][:count])
                            for row in items
                        )
                        / n
                        if n
                        else None
                    )
        if n:
            answers = [
                answer
                for row in items
                for answer in ([row["greedy"]] if "greedy" in row else [])
                + row.get("samples", [])
            ]
            result["truncated"] = sum(s["finish_reason"] == "length" for s in answers)
            result["parse_failures"] = sum(not s["parsed"] for s in answers)
        return result

    return dict(
        overall=aggregate(rows),
        bins={
            f"{lo}<=H<{hi}": aggregate([r for r in rows if lo <= r["horizon"] < hi])
            for lo, hi in bins
        },
    )


def load_progress(path, data, samples=16):
    """Keep complete JSONL rows; an interrupted final write is regenerated."""
    if not path.exists():
        return {}
    questions = {row["id"]: row for row in data}
    done, committed_bytes = {}, 0
    with path.open("rb+") as stream:
        for line in stream:
            if not line.endswith(b"\n"):
                stream.truncate(committed_bytes)
                break
            result = json.loads(line)
            question_id = result["id"]
            if question_id in done or question_id not in questions:
                raise ValueError("duplicate or unknown question in evaluation progress")
            if result["horizon"] != questions[question_id]["horizon"]:
                raise ValueError("evaluation horizon changed")
            if samples and [s["index"] for s in result["samples"]] != list(
                range(samples)
            ):
                raise ValueError(
                    "incomplete or reordered samples in evaluation progress"
                )
            done[question_id] = result
            committed_bytes += len(line)
    return done


def run(config, checkpoint, split, output, *, samples, batch_size=128,
        source=None, bins=None):
    configure_vllm_devices()
    from vllm import LLM, SamplingParams

    if samples < 0 or batch_size < 1:
        raise ValueError("samples must be nonnegative and batch_size must be positive")
    task = config["task"]
    sampling_seed = config.get("sampling_seed", 42)
    data_path = Path(source) if source is not None else split_path(config["data_root"], task, split)
    if bins is None:
        bins = PAPER_BINS[task]
    sampling_settings = {
        name: config.get(name, SETTINGS[task][name])
        for name in ("temperature", "top_p", "top_k", "max_new_tokens", "max_model_len")
    }
    if samples == 0:
        sampling_settings.update(temperature=0, top_p=1.0, top_k=-1)
    mode = "greedy" if samples == 0 else f"sample-{samples}"
    output = Path(output) / mode
    if (Path(checkpoint) / "complete.json").is_file():
        snapshot_step = read_json(Path(checkpoint) / "complete.json")["step"]
    elif (Path(checkpoint) / "training_complete.json").is_file():
        snapshot_step = read_json(Path(checkpoint) / "training_complete.json")["max_steps"]
    else:
        raise ValueError("snapshot is incomplete")
    allowed = (
        config["validation_steps"] if split == "validation" else config["test_steps"]
    )
    if snapshot_step not in allowed:
        raise ValueError("checkpoint is outside the fixed evaluation schedule")
    data = list(records(data_path))
    if not data or len({r["id"] for r in data}) != len(data):
        raise ValueError("evaluation requires nonempty unique question IDs")
    if any(sum(lo <= r["horizon"] < hi for lo, hi in bins) != 1 for r in data):
        raise ValueError("evaluation data includes questions outside the fixed bins")
    eval_settings = dict(
        checkpoint=str(Path(checkpoint).resolve()),
        step=snapshot_step,
        task=task,
        split=split,
        decoding=sampling_settings,
        samples=samples,
        seed=sampling_seed,
        source=str(data_path.resolve()),
        bins=bins,
    )
    output.mkdir(parents=True, exist_ok=True)
    settings_path = output / "eval_settings.json"
    if settings_path.exists() and read_json(settings_path) != eval_settings:
        raise ValueError(
            "evaluation output belongs to a different checkpoint or evaluation settings"
        )
    if not settings_path.exists() and (output / "predictions.jsonl").exists():
        raise ValueError("existing evaluation progress has no evaluation settings")
    write_json(settings_path, eval_settings)
    saved = output / "predictions.jsonl"
    done = load_progress(saved, data, samples)
    if (output / "complete.json").exists():
        if len(done) != len(data):
            raise ValueError("completed evaluation is missing predictions")
        return
    model = LLM(
        model=str(checkpoint),
        tokenizer=str(checkpoint),
        dtype="bfloat16",
        max_model_len=sampling_settings["max_model_len"],
        seed=sampling_seed,
        gpu_memory_utilization=0.85,
    )
    params = SamplingParams(
        n=max(1, samples),
        temperature=sampling_settings["temperature"],
        top_p=sampling_settings["top_p"],
        top_k=sampling_settings["top_k"],
        seed=sampling_seed,
        max_tokens=sampling_settings["max_new_tokens"],
    )
    pending = [row for row in data if row["id"] not in done]
    for start in range(0, len(pending), batch_size):
        batch = pending[start : start + batch_size]
        prompts = []
        for row in batch:
            prompt = TASKS[task].render(row)[0]
            prompts.append(prompt if prompt.endswith("\n") else prompt + "\n")
        started = time.monotonic()
        outputs = model.generate(prompts, params, use_tqdm=False)
        generation_seconds = time.monotonic() - started
        if len(outputs) != len(batch):
            raise ValueError("missing question outputs")
        with saved.open("a") as stream:
            for row, output_row in zip(batch, outputs):
                answers = sorted(output_row.outputs, key=lambda s: s.index)
                if [s.index for s in answers] != list(range(max(1, samples))):
                    raise ValueError("incomplete or reordered sample indices")
                scored = [
                    dict(
                        index=value.index,
                        text=value.text,
                        tokens=len(value.token_ids),
                        finish_reason=value.finish_reason,
                        truncated=value.finish_reason == "length",
                        **TASKS[task].score(row, value.text),
                    )
                    for value in answers
                ]
                result = dict(
                    id=row["id"],
                    horizon=row["horizon"],
                    batch_generation_seconds=generation_seconds,
                )
                if samples:
                    result["samples"] = scored
                else:
                    result["greedy"] = scored[0]
                stream.write(json.dumps(result, ensure_ascii=False) + "\n")
                done[row["id"]] = result
    summary = summarize(
        [done[row["id"]] for row in data], bins, samples, strict=task == "quickselect"
    )
    write_json(output / "metrics.json", summary)
    write_json(
        output / "complete.json",
        dict(
            checkpoint=str(checkpoint),
            step=snapshot_step,
            split=split,
            rows=len(data),
            samples=samples,
            seed=sampling_seed,
        ),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", required=True)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--split", choices=["validation", "test"], required=True)
    p.add_argument("--output", required=True)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--greedy", dest="samples", action="store_const", const=0)
    mode.add_argument("--samples", type=int, help="random answers per question")
    p.add_argument(
        "--batch-size", type=int, default=128, help="questions per vLLM call"
    )
    p.add_argument("--source", type=Path, help="override the split data file")
    p.add_argument("--bins", type=json.loads, help="horizon bins as a JSON list")
    a = p.parse_args()
    run(
        read_json(a.config),
        a.checkpoint,
        a.split,
        a.output,
        samples=a.samples,
        batch_size=a.batch_size,
        source=a.source,
        bins=a.bins,
    )


if __name__ == "__main__":
    main()
