"""Fresh shallow-OOD problems in a fixed order, shared by GRPO and self-generated SFT."""
import argparse
from hashlib import sha256
from itertools import count, cycle, islice, product
from pathlib import Path

from reasoning.config import split_path
from reasoning.generators import algorithmic
from reasoning.store import records, write_records
from reasoning.tasks import TASKS, gsm

INTERVALS = {"maze": (200, 500, 50), "quickselect": (140, 300, 40), "gsm": (26, 41, 5)}


def checkpoint(root, task, method):
    return Path(root) / "checkpoints" / task / method


def test_source(root, task):
    return split_path(root, task, "test")


def problem_key(task, row):
    return sha256(TASKS[task].identity(row).encode()).digest()


def excluded_keys(root, task):
    paths = (split_path(root, task, split) for split in ("train", "validation", "test"))
    return {problem_key(task, row) for path in paths for row in records(path)}


def candidates(task, lo, hi, group, seed, upstream):
    if task == "gsm":
        from reasoning.generators import gsm as gen_gsm_test
        import contextlib
        import os

        with open(os.devnull, "w") as quiet:
            for attempt in count():
                with contextlib.redirect_stdout(quiet):
                    native, _ = gen_gsm_test.generate_candidate(
                        upstream, seed, lo, group, attempt, namespace="continued_training",
                    )
                if native and lo <= native["metrics"]["W"] < hi:
                    yield gsm.convert(native)
    else:
        shard = dict(task=task, h_low=lo, h_high=hi, k_bin=group,
                     name=f"continued_{seed}_{task}_{lo}_{group}")
        for attempt in count():
            row, _ = algorithmic.generate_candidate(shard, attempt)
            if row is not None:
                yield row


def iter_pool(task, root, seed=43, upstream=None):
    """Cycle over equal-width bins and templates/rank buckets; skip existing problems."""
    seen = excluded_keys(root, task)
    low, high, width = INTERVALS[task]
    if task == "gsm":
        from reasoning.generators import gsm as gen_gsm_test
        groups = gen_gsm_test.TEMPLATES
        if upstream is None:
            upstream = Path("../gsm_infinite")
    else:
        groups = algorithmic.K_BINS if task == "quickselect" else [None]

    streams = [candidates(task, lo, lo + width, group, seed, upstream)
               for lo, group in product(range(low, high, width), groups)]
    for stream in cycle(streams):
        for row in stream:
            key = problem_key(task, row)
            if key not in seen:
                seen.add(key)
                yield row
                break


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path, help="Main release_data directory")
    parser.add_argument("--task", required=True, choices=INTERVALS)
    parser.add_argument("--count", type=int, default=32000)
    parser.add_argument("--seed", type=int, default=43)
    parser.add_argument("--upstream", type=Path, help="GSM-Infinite checkout")
    parser.add_argument("--output", type=Path, required=True, help="Canonical .jsonl.gz")
    args = parser.parse_args()
    rows = iter_pool(args.task, args.root, args.seed, args.upstream)
    write_records(args.output, islice(rows, args.count))


if __name__ == "__main__":
    main()
