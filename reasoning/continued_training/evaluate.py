"""Evaluate continued SFT or GRPO with the main task evaluator and decoding settings."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

from reasoning.continued_training.pool import checkpoint, test_source
from reasoning.store import write_json

# ID, shallow OOD (continued training), then deeper OOD.
TEST_BINS = {"maze": [[100, 200], [200, 500], [500, 650]],
             "quickselect": [[60, 140], [140, 300], [300, 380]],
             "gsm": [[16, 26], [26, 41], [41, 61]]}


def evaluate_pair(task, root, output, before, after, steps, batch_size=128):
    output = Path(output)
    config = output / "evaluation.json"
    write_json(config, dict(task=task, data_root=str(root), test_steps=[80000, steps], sampling_seed=42))
    for label, model in [("before", before), ("after", after)]:
        for mode in [["--greedy"], ["--samples", "16"]]:
            subprocess.run([sys.executable, "-m", "reasoning.evaluate", "--config", str(config),
                            "--checkpoint", str(model), "--split", "test", "--output", str(output / label),
                            "--source", str(test_source(root, task)), "--bins", json.dumps(TEST_BINS[task]),
                            "--batch-size", str(batch_size), *mode], check=True)


def main():
    parser = argparse.ArgumentParser(description="Compare a self-generated SFT model to its Full starting point")
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--work", required=True, type=Path)
    parser.add_argument("--task", required=True, choices=TEST_BINS)
    parser.add_argument("--method", required=True, choices=["full", "sedo"])
    parser.add_argument("--steps", type=int, default=20000)
    parser.add_argument("--batch-size", type=int, default=128)
    args = parser.parse_args()
    run = args.work / args.task / "runs" / args.method
    after = run / "snapshots" / f"step-{args.steps:06d}"
    evaluate_pair(args.task, args.root, run / "evaluation", checkpoint(args.root, args.task, "full"),
                  after, args.steps, args.batch_size)


if __name__ == "__main__":
    main()
