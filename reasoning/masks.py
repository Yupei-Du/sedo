"""Fixed independent Bernoulli choices, shared by paired methods."""

import random
from decimal import Decimal
from pathlib import Path
import shlex
from .store import seed_for


def probability_name(probability):
    if not 0 <= probability <= 1:
        raise ValueError("probability must be in [0,1]")
    probability = 0.0 if probability == 0 else float(probability)
    return "p" + format(Decimal(str(probability)), "f").replace(".", "")


def training_mask_path(root, task, method, tokenizer_key, group, probability):
    name = probability_name(probability)
    if method in ("full", "fresh_full"):
        return None
    folder = Path(root) / "cache" / task / "masks"
    path = (
        folder / "token" / tokenizer_key / f"{name}_s42.selected.arrow"
        if method in ("token_drop", "mft")
        else folder / "step" / f"group{group}_{name}_s42.selected.arrow"
    )
    if not path.is_file():
        raise FileNotFoundError(
            f"Missing masks: {path}\nGenerate with: python -m reasoning.prepare "
            f"--root {shlex.quote(str(root))} --task {task} masks --probability {probability}"
        )
    return path


def step_masks(source_id, count, group_size=1, probability=0.3, seed=42):
    probability_name(probability)
    probability = float(probability)
    if group_size < 1:
        raise ValueError("group_size must be positive")
    result = []
    for view in range(4):
        rng = random.Random(
            seed_for(seed, "step", source_id, view, group_size, probability)
        )
        result.append(
            [
                i
                for start in range(0, count, group_size)
                if rng.random() < probability
                for i in range(start, min(start + group_size, count))
            ]
        )
    return result


def token_masks(source_id, eligible, tokenizer_identity, probability=0.3, seed=42):
    probability_name(probability)
    probability = float(probability)
    result = []
    for view in range(4):
        rng = random.Random(
            seed_for(seed, "token", source_id, view, tokenizer_identity, probability)
        )
        result.append([i for i in eligible if rng.random() < probability])
    return result
