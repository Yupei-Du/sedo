"""Files shared by the fixed recurrence study."""
import gzip
import json
from pathlib import Path

SOURCES = {"answer": "direct_arithmetic_v1", "gold": "scale_test_v1"}


def read_jsonl(path):
    opener = gzip.open if str(path).endswith(".gz") else open
    with opener(path, "rt") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")


def write_jsonl(path, rows):
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))


def prediction_cases(model, suite, tokenizer, limit=None, *, source=None):
    """Read one suite and tokenize its text with the model used for inference."""
    if source is None and suite == "answer":
        from looping.arithmetic_data import build

        records, cases = build()
    else:
        folder = source or Path("release_data/looping/suites") / SOURCES[suite]
        if not (folder / "cases.jsonl").is_file() and source is None:
            raise FileNotFoundError("Prepare the GSM prompts with python -m looping.scale_data")
        cases = read_jsonl(folder / "cases.jsonl")
        records = read_jsonl(folder / "records.jsonl")
    if model == "olmo" and suite == "answer":
        cases = [c for c in cases if c["shots"] == 3]
    if suite == "gold" and model != "tinyllama":
        cases = [c for c in cases if c["condition"] != "answer"]
    cases = cases[:limit]
    for case in cases:
        case["input_ids"] = tokenizer.encode(case["prompt"])
        case["prompt_tokens"] = len(case["input_ids"])
    return cases, {r["source_id"]: r for r in records}


def prepare_suites(models):
    """Export model-specific copies for users who want to prepare inputs separately."""
    import argparse
    from transformers import AutoTokenizer

    parser = argparse.ArgumentParser(description=prepare_suites.__doc__)
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    for model, name in models.items():
        tokenizer = AutoTokenizer.from_pretrained(name)
        for suite, directory in SOURCES.items():
            cases, records = prediction_cases(model, suite, tokenizer, source=args.source_root / directory)
            dest = args.output / model / suite
            dest.mkdir(parents=True, exist_ok=True)
            write_jsonl(dest / "records.jsonl", records.values())
            write_jsonl(dest / "cases.jsonl", cases)


def completed_predictions(output, cases, settings):
    """Validate saved predictions and return completed case IDs."""
    output.mkdir(parents=True, exist_ok=True)
    meta = output / "model.json"
    path = output / "predictions.jsonl"
    if path.exists():
        previous = json.loads(meta.read_text())
        if any(previous.get(k) != v for k, v in settings.items()):
            raise ValueError(f"{output} contains predictions for a different model or condition")
    by_id = {c["case_id"]: c for c in cases}
    if len(by_id) != len(cases):
        raise ValueError("Duplicate case IDs in the input")
    done = set()
    for row in read_jsonl(path) if path.exists() else ():
        key = row["case_id"]
        case = by_id.get(key)
        if case is None or key in done:
            raise ValueError(f"Unknown or repeated prediction case: {key}")
        if any(field in row and row[field] != case[field] for field in ("prompt", "gold")):
            raise ValueError(f"Existing predictions do not match the input cases: {key}")
        done.add(key)
    write_json(meta, settings)
    return done
