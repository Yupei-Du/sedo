"""Matched OOD history deletions. Run from the repository root:

python -m reasoning.analysis.history_deletion prepare TASK QUESTIONS OUTPUT
python -m reasoning.analysis.history_deletion run CASE_DIR/maze.jsonl.gz CHECKPOINT RUN_DIR

prepare writes one case per target, with one history and three lists of removed
line indices. run writes per-question predictions and a summary for one checkpoint.
"""
import argparse
from collections import Counter, defaultdict
from itertools import islice
from pathlib import Path
import random
import re
from time import monotonic

from reasoning.store import records, seed_for, write_json, write_records
from reasoning.tasks import maze, quickselect


def references(expr):
    if expr["op"] == "ref":
        return {expr["node_id"]}
    return set().union(*(references(arg) for arg in expr.get("args", [])))


def gsm_case(q):
    candidates = [j for j, step in enumerate(q["steps"])
                  if j > 0 and step["expression"]["op"] in ("add", "sub", "mul")]
    if not candidates:
        return None
    rng = random.Random(seed_for(42, "prefix-target", "gsm", q["id"]))
    i = rng.choice(candidates)
    history, target = q["steps"][:i], q["steps"][i]
    direct = references(target["expression"])
    nodes = {n["node_id"]: n for n in q["problem"]["nodes"]}
    ancestors, pending = set(), list(direct)
    while pending:
        node = pending.pop()
        if node not in ancestors:
            ancestors.add(node)
            pending.extend(references(nodes[node]["expression"]))
    relevant = [j for j, s in enumerate(history) if s["node_id"] in direct]
    other = [j for j, s in enumerate(history) if s["node_id"] not in ancestors]
    if not relevant or not other:
        return None
    rng = random.Random("gsm-deletion-42:" + q["id"])
    picked = rng.choice(relevant)
    distance = min(abs(j - picked) for j in other)
    control = rng.choice([j for j in other if abs(j - picked) == distance])
    equation, value = target["text"].rsplit("=", 1)
    return dict(task="gsm", id=q["id"], horizon=q["horizon"], target_step=i,
                prompt=q["problem"]["prompt"], steps=[s["text"] for s in history],
                cue=equation + "=", target=value,
                removed=dict(complete=[], nonancestor=[control], direct_dependency=[picked]))


def quickselect_target(q):
    steps = q["steps"]
    previous_hi = len(q["problem"]["values"])
    partitions, candidates = [], []
    current = {"L": [], "R": []}
    for i, step in enumerate(steps):
        if step["kind"] in current:
            current[step["kind"]].append(i)
            continue
        side = "L" if step["hi"] != previous_hi else "R"
        if len(current[side]) >= 4:
            candidates.append((i, len(partitions), side))
        partitions.append(current)
        current = {"L": [], "R": []}
        previous_hi = step["hi"]
    if not candidates:
        return None
    rng = random.Random(seed_for(42, "qs_intervention", q["id"]))
    i, partition, side = rng.choice(candidates)
    current = partitions[partition][side]
    rng = random.Random(seed_for(42, "qs_current_lr", q["id"], i))
    removed = sorted(rng.sample(current, len(current))[:4])
    for earlier in reversed(partitions[:partition]):
        if len(earlier[side]) >= 4:
            rng = random.Random(seed_for(42, "qs_earlier_lr", q["id"], i))
            return i, sorted(rng.sample(earlier[side], 4)), removed
    return None


def quickselect_case(q):
    target = quickselect_target(q)
    if target is None:
        return None
    i, earlier, current = target
    prompt, lines, _ = quickselect.render(q)
    states = [[s["k"], s["lo"], s["hi"], s["values"]]
              for s in q["steps"][i:] if s["kind"] == "Q"]
    return dict(task="quickselect", id=q["id"], horizon=q["horizon"], target_step=i,
                prompt=prompt, steps=lines[:i], cue="Q", gold_states=states,
                removed=dict(complete=[], earlier_4=earlier, current_4=current))


def maze_case(q):
    path = [tuple(pos) for pos in q["answer"]]
    if len(path) < 6:
        return None
    rng = random.Random(seed_for(42, "maze_intervention", q["id"]))
    i = rng.randrange(1, len(path) - 4)
    events = defaultdict(list)
    for j, step in enumerate(q["steps"]):
        events[tuple(step["pos"])].append(j)
    paired = {cell for cell, indices in events.items()
              if sorted(q["steps"][j]["action"] for j in indices) == ["close", "create"]}
    needed = path[i-1:i+1]
    path_cells = set(path)
    off_path = [cell for cell in events if cell in paired and cell not in path_cells]
    if not paired.issuperset(needed) or len(off_path) < 2:
        return None
    rng = random.Random(seed_for(42, "maze_off_path_4_events", q["id"]))
    control = rng.sample(off_path, 2)
    prompt, steps, answer = maze.render(q)
    header, coords = answer.split("\n", 1)
    coords = coords.split()
    return dict(task="maze", id=q["id"], horizon=q["horizon"], path_index=i,
                prompt=prompt, steps=steps, cue=header + "\n" + " ".join(coords[:i]) + " ",
                target=coords[i], removed=dict(complete=[],
                    off_path_4_events=sorted(j for cell in control for j in events[cell]),
                    previous_and_target=sorted(j for cell in needed for j in events[cell])))


def prepare(task, questions):
    low, high = {"gsm": (26, 61), "quickselect": (140, 380), "maze": (200, 650)}[task]
    build = {"gsm": gsm_case, "quickselect": quickselect_case, "maze": maze_case}[task]
    for question in records(questions):
        if low <= question["horizon"] < high:
            case = build(question)
            if case is not None:
                yield case


def prefix(case, removed):
    return case["prompt"] + "".join(line + "\n" for i, line in enumerate(case["steps"])
                                    if i not in removed) + case["cue"]


def field_em(model, tokenizer, prefix_text, target, suffix):
    import torch

    text = prefix_text + target + suffix
    encoded = tokenizer(text, return_offsets_mapping=True, return_tensors="pt")
    offsets = encoded.pop("offset_mapping")[0].tolist()
    start, end = len(prefix_text), len(prefix_text) + len(target)
    positions = [i for i, (a, b) in enumerate(offsets)
                 if b > start and a < end and text[max(start, a):min(end, b)].strip()]
    assert positions
    positions = torch.tensor(positions, device=model.device)
    inputs = encoded.to(model.device)
    logits = model(**inputs, logits_to_keep=positions - 1, use_cache=False).logits[0]
    return bool(logits.argmax(-1).eq(inputs.input_ids[0, positions]).all())


def q_status(text, states):
    line = text.split("\n", 1)[0].strip()
    match = re.fullmatch(r"([+-]?\d+)\s+(\d+)\s*:\s*(\d+)\s*\|\s*([+-]?\d+(?:\s+[+-]?\d+)*)", line)
    if match:
        state = [int(match[1]), int(match[2]), int(match[3]), list(map(int, match[4].split()))]
        for i, gold in enumerate(states):
            if state == gold:
                return "skip" if i else "direct"
    return "miss"


def quickselect_predictions(cases, checkpoint):
    from reasoning.evaluate import configure_vllm_devices

    configure_vllm_devices()
    from vllm import LLM, SamplingParams

    engine = LLM(model=str(checkpoint), dtype="bfloat16", max_model_len=8192,
                 gpu_memory_utilization=.85, seed=42)
    params = SamplingParams(temperature=0, max_tokens=1024, stop=["\n"],
                            include_stop_str_in_output=True)
    started, done = monotonic(), 0
    while batch := list(islice(cases, 64)):
        prompts = [prefix(case, removed) for case in batch for removed in case["removed"].values()]
        answers = iter(engine.generate(prompts, params, use_tqdm=False))
        for case in batch:
            predictions = {}
            for name in case["removed"]:
                text = next(answers).outputs[0].text
                status = q_status(text, case["gold_states"])
                predictions[name] = dict(text=text, status=status, correct=status in ("direct", "skip"))
            yield dict(id=case["id"], predictions=predictions)
        done += len(batch)
        print(f"Quickselect deletion: {done} cases in {monotonic() - started:.1f}s", flush=True)


def field_predictions(cases, checkpoint):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(checkpoint, padding_side="left")
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    torch.backends.cuda.enable_cudnn_sdp(False)
    model = AutoModelForCausalLM.from_pretrained(checkpoint, torch_dtype=dtype).to(device).eval()
    with torch.inference_mode():
        for case in cases:
            suffix = " " if case["task"] == "maze" else "\n"
            predictions = {name: dict(correct=field_em(model, tokenizer, prefix(case, removed),
                                                       case["target"], suffix))
                           for name, removed in case["removed"].items()}
            yield dict(id=case["id"], predictions=predictions)


def run(cases, checkpoint, output):
    case = next(records(cases))
    if case["task"] == "quickselect":
        predictions = quickselect_predictions(records(cases), checkpoint)
    else:
        predictions = field_predictions(records(cases), checkpoint)
    path = output / "predictions.jsonl.gz"
    write_records(path, predictions)
    complete, other, relevant = case["removed"]
    counts, direct, skip = Counter(), Counter(), Counter()
    n = 0
    for row in records(path):
        n += 1
        for name, prediction in row["predictions"].items():
            counts[name] += prediction["correct"]
            direct[name] += prediction.get("status") == "direct"
            skip[name] += prediction.get("status") == "skip"
    accuracy = {name: 100 * counts[name] / n for name in (complete, other, relevant)}
    summary = dict(task=case["task"], checkpoint=str(checkpoint), cases=str(cases), questions=n,
                   correct=counts, accuracy_pct=accuracy, other_minus_relevant_pp=accuracy[other]-accuracy[relevant])
    if case["task"] == "quickselect":
        summary.update(direct_pct={k: 100*v/n for k, v in direct.items()},
                       skip_pct={k: 100*v/n for k, v in skip.items()})
    write_json(output / "summary.json", summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    prep = commands.add_parser("prepare")
    prep.add_argument("task", choices=["gsm", "quickselect", "maze"])
    prep.add_argument("questions", type=Path, help="Canonical test questions")
    prep.add_argument("output", type=Path)
    score = commands.add_parser("run")
    score.add_argument("cases", type=Path)
    score.add_argument("checkpoint", type=Path)
    score.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.command == "prepare":
        write_records(args.output, prepare(args.task, args.questions))
    else:
        run(args.cases, args.checkpoint, args.output)
