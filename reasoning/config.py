"""Task settings and training configurations."""

from pathlib import Path

MODELS = {
    "qwen06": "Qwen/Qwen3-0.6B-Base",
    "qwen17": "Qwen/Qwen3-1.7B-Base",
    "gemma": "google/gemma-3-1b-pt",
}
METHODS = ("full", "fresh_full", "sedo", "mft", "token_drop")
TASKS = {
    "maze": dict(
        capacity=8192,
        global_batch=4,
        train_range=[100, 200],
        temperature=1.0,
        top_p=1.0,
        top_k=-1,
        max_new_tokens=7680,
        max_model_len=16384,
    ),
    "quickselect": dict(
        capacity=8192,
        global_batch=4,
        train_range=[60, 140],
        temperature=1.0,
        top_p=1.0,
        top_k=-1,
        max_new_tokens=7680,
        max_model_len=8192,
    ),
    "gsm": dict(
        capacity=2048,
        global_batch=16,
        train_range=[16, 26],
        temperature=0.6,
        top_p=0.95,
        top_k=20,
        max_new_tokens=1536,
        max_model_len=2048,
    ),
}


PAPER_BINS = {
    "maze": [[h, h + 50] for h in range(100, 650, 50)],
    "quickselect": [[h, h + 40] for h in range(60, 380, 40)],
    "gsm": [[16, 26]] + [[h, h + 5] for h in range(26, 61, 5)],
}


def split_path(root, task, split):
    return Path(root) / "data" / task / f"{split}.jsonl.gz"


def configuration(task, model, method, views, root):
    assert method in (*METHODS, "sedo_r") and views in (4, 8)
    steps = 40000 if views == 4 else 80000
    return dict(
        task=task,
        model=MODELS[model],
        tokenizer_key="gemma" if model == "gemma" else "qwen",
        method=method,
        views=views,
        step_group_size=1,
        probability=0.3,
        seed=42,
        sampling_seed=42,
        data_root=str(root),
        output_dir=f"{root}/runs/{task}/{model}/{method}/v{views}_s42",
        max_steps=steps,
        validation_steps=list(range(steps // 4, steps + 1, steps // 4)),
        snapshot_steps=list(range(10000, steps + 1, 10000)),
        test_steps=[steps],
        recovery_every=1000,
        learning_rate=3e-5 if task == "gsm" and model != "qwen06" else 5e-5,
        lr_schedule="warmup_cosine",
        warmup_steps=1000,
        min_lr_ratio=0.1,
        betas=[0.9, 0.999],
        epsilon=1e-8,
        weight_decay=0.0,
        max_grad_norm=1.0,
        microbatch=1,
        devices=1,
        precision="bf16-mixed",
        accelerator="cuda",
        gradient_checkpointing=True,
        attention="flex",
        **{key: value for key, value in TASKS[task].items() if key != "train_range"},
    )
