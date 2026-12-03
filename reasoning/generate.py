"""Generate a fresh main-task split. Run with python -m reasoning.generate --help."""
import argparse
import fcntl
from collections import deque
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack, redirect_stdout
from itertools import count, islice
import os
import random
from pathlib import Path
from tempfile import TemporaryDirectory

from .config import MODELS, PAPER_BINS, TASKS, split_path
from .generators import algorithmic, gsm
from .store import seed_for, write_json, write_records
from .tasks import TASKS as ADAPTERS

# Counts are base training problems (before views), or held-out questions.
COUNTS = {
    "maze": {"train": 116780, "validation": 1100, "test": 5500},
    "quickselect": {"train": 159266, "validation": 800, "test": 4000},
    "gsm": {"train": 404970, "validation": 2700, "test": 18000},
}


def cells(task, split):
    if task == "gsm":
        stop = 26 if split == "train" else 61
        return [(h, h + 1, gsm.TEMPLATES[(i + h - 16) % 3])
                for h in range(16, stop) for i in range(3)]
    intervals = PAPER_BINS[task]
    if split == "train":
        low, high = TASKS[task]["train_range"]
        width = 25 if task == "maze" else 40
        intervals = [(h, h + width) for h in range(low, high, width)]
    groups = algorithmic.K_BINS if task == "quickselect" else [None]
    return [(lo, hi, group) for lo, hi in intervals for group in groups]


def jobs(args, role):
    strata = cells(args.task, args.split)
    # First distribute across horizons, then distribute each horizon's remainder
    # across rank buckets/templates. Small samples still cover several horizons.
    groups = {"maze": 1, "quickselect": 4, "gsm": 3}[args.task]
    strata = [stratum for i in range(groups) for stratum in strata[i::groups]]
    for i, (lo, hi, group) in enumerate(strata):
        quota = args.count // len(strata) + (i < args.count % len(strata))
        for start in range(0, quota, 16):
            stream = f"{args.seed}/{args.task}/{args.split}/{role}/{lo}/{group}/{start}"
            yield (args.task, args.split, lo, hi, group, stream, args.upstream), min(16, quota - start)


def candidates(spec, start=0):
    task, split, lo, hi, group, stream, upstream = spec
    shard = dict(task=task, name=stream, h_low=lo, h_high=hi, k_bin=group)
    with ExitStack() as stack:
        quiet = stack.enter_context(open(os.devnull, "w")) if task == "gsm" else None
        for index in count(start):
            if task == "gsm":
                with redirect_stdout(quiet):
                    native, _ = gsm.generate_candidate(upstream, 0, lo, group, index, namespace=stream, split=split)
                if native is None or native["metrics"]["W"] != lo:
                    continue
                row = ADAPTERS[task].convert(native)
                key = row["problem"]["core_id"]
            else:
                row, _ = algorithmic.generate_candidate(shard, index)
                if row is None:
                    continue
                key = row["id"]
            # Partition by the problem itself so splits are disjoint even when
            # generated independently, in a different order or with another seed.
            if int(key[:8], 16) % 3 == ("train", "validation", "test").index(split):
                yield index, key, row


def draw(job):
    spec, size = job
    return list(islice(candidates(spec), size))


def draw_batches(plans, workers):
    if workers == 1:
        for plan in plans:
            yield plan, draw(plan)
        return
    # Keep a bounded number of batches in memory, preserving the serial order.
    with ProcessPoolExecutor(workers) as pool:
        pending = deque()
        for plan in plans:
            pending.append((plan, pool.submit(draw, plan)))
            if len(pending) >= 2 * workers:
                first, result = pending.popleft()
                yield first, result.result()
        for plan, result in pending:
            yield plan, result.result()


def generate(args):
    task, split = args.task, args.split
    path = split_path(args.root, task, split)
    if path.exists() or (split == "train" and (args.root / "cache" / task).exists()):
        raise FileExistsError(f"{path} or its training cache already exists; choose a fresh --root")
    path.parent.mkdir(parents=True, exist_ok=True)
    tokenizers = {}
    if split == "train":
        from transformers import AutoTokenizer

        for key, name in (("qwen", args.qwen_tokenizer), ("gemma", args.gemma_tokenizer)):
            if name:
                tokenizers[key] = AutoTokenizer.from_pretrained(name)
    seen = set()

    def fits(row):
        if not tokenizers:
            return True
        prompt, steps, answer = ADAPTERS[task].render(row)
        text = prompt.rstrip("\n") + "\n" + "".join(step + "\n" for step in steps) + answer
        return all(len(tok(text, verbose=False)["input_ids"]) + 1 <= TASKS[task]["capacity"]
                   for tok in tokenizers.values())

    def rows():
        for role in range(5 if args.with_fresh else 1):
            for (spec, _), batch in draw_batches(jobs(args, role), args.workers):
                extras = candidates(spec, batch[-1][0] + 1)
                for _, key, row in batch:
                    while key in seen or not fits(row):
                        _, key, row = next(extras)
                    seen.add(key)
                    if len(seen) % 5000 == 0:
                        print(f"{task} {split}: {len(seen):,} questions", flush=True)
                    yield row

    # Stage in the destination filesystem. A failed/interrupted run can be retried.
    with TemporaryDirectory(dir=path.parent) as tmp:
        tmp = Path(tmp)
        write_records(tmp / path.name, rows())
        if split == "train":
            n = args.count
            fresh = []
            if args.with_fresh:
                # Match four independently shuffled fresh pools to the base draw.
                by_role = []
                for role in range(1, 5):
                    indices = list(range(role * n, (role + 1) * n))
                    random.Random(seed_for(args.seed, "fresh", role)).shuffle(indices)
                    by_role.append(indices)
                fresh = list(zip(*by_role))
            write_json(tmp / "selection.json", dict(base_rows=list(range(n)), fresh_rows=fresh, four_view_base_count=n))
        # Two simultaneous commands may finish the same split. Publish it once.
        directory = os.open(path.parent, os.O_RDONLY)
        try:
            fcntl.flock(directory, fcntl.LOCK_EX)
            if path.exists():
                raise FileExistsError(path)
            if split == "train":
                (tmp / "selection.json").replace(path.parent / "selection.json")
            (tmp / path.name).replace(path)
        finally:
            os.close(directory)
    print(f"{len(seen):,} questions written to {path}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("release_data"))
    parser.add_argument("--task", choices=COUNTS, required=True)
    parser.add_argument("--split", choices=("train", "validation", "test"), required=True)
    parser.add_argument("--count", type=int, help="Override the total number of questions (base questions for train)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--with-fresh", action="store_true", help="Also generate four fresh training questions per base question")
    parser.add_argument("--upstream", type=Path, help="Path to the GSM-Infinite checkout")
    parser.add_argument("--qwen-tokenizer", default=MODELS["qwen06"], help="Tokenizer for the training length limit")
    parser.add_argument("--gemma-tokenizer", help="Also filter training questions for Gemma when comparing backbones")
    args = parser.parse_args()
    if args.count is None:
        args.count = COUNTS[args.task][args.split]
    if args.count < 1 or args.workers < 1:
        parser.error("--count and --workers must be positive")
    if args.task == "gsm" and args.upstream is None:
        parser.error("GSM generation requires --upstream")
    if args.with_fresh and args.split != "train":
        parser.error("--with-fresh applies to train")
    generate(args)


if __name__ == "__main__":
    main()
