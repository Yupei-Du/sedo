"""OOD gold-prefix experiment. Run from the repository root:

python -m reasoning.analysis.gold_prefix prepare TASK TEST_JSONL CASES.jsonl.gz
python -m reasoning.analysis.gold_prefix run TASK CASES.jsonl.gz CHECKPOINT OUTPUT
python -m reasoning.analysis.gold_prefix summarize TASK CASES.jsonl.gz RECORDS OUTPUT
"""
import argparse
import json
from itertools import islice
from pathlib import Path
import random
import re

import numpy as np
import pandas as pd

from reasoning.analysis.utils import BINS, summarize
from reasoning.store import records, write_records
from reasoning.tasks import gsm, maze, quickselect


def quickselect_case(question):
    steps = question["steps"]
    indices = [i for i, step in enumerate(steps) if step["kind"] == "Q"]
    j = random.Random("quickselect-q-42:" + question["id"]).randrange(len(indices))
    i = indices[j]
    length = len(question["problem"]["values"])
    if j:
        previous = steps[indices[j - 1]]
        length = previous["hi"] - previous["lo"]
    prompt, lines, _ = quickselect.render(question)
    states = [[s["k"], s["lo"], s["hi"], s["values"]] for s in (steps[k] for k in indices[j:])]
    return dict(task="quickselect", id=question["id"], horizon=question["horizon"],
                target_step=i, round=j + 1, rounds=len(indices), later=len(indices)-j-1,
                partition_length=length, gold_states=states, dropped_steps=[],
                prefixes={"complete": prompt + "".join(line + "\n" for line in lines[:i]) + "Q"})


def score_q(case, text):
    # The prompt already supplies the Q marker. Match the entire generated line.
    line = text.split("\n", 1)[0].strip()
    match = re.fullmatch(r"([+-]?\d+)\s+(\d+)\s*:\s*(\d+)\s*\|\s*([+-]?\d+(?:\s+[+-]?\d+)*)", line)
    if not match:
        return dict(status="unparsed", parsed=False, correct=False)
    actual = [int(match[1]), int(match[2]), int(match[3]), list(map(int, match[4].split()))]
    gold = case["gold_states"]
    fields = {name + "_correct": a == b for name, a, b in zip(("k", "lo", "hi", "array"), actual, gold[0])}
    for skipped, state in enumerate(gold):
        if actual == state:
            return dict(status="skip" if skipped else "direct", skipped=skipped, parsed=True, correct=True, **fields)
    return dict(status="unmatched", parsed=True, correct=False, **fields)


def maze_complete_case(row):
    prompt, steps, answer = maze.render(row)
    answer_header, target_text = answer.split("\n", 1)
    return dict(
        id=row["id"], task="maze", horizon=row["horizon"],
        target_step=len(steps), target_text=target_text,
        target=dict(problem=row["problem"], shortest_nodes=len(row["answer"])),
        kept_steps=list(range(len(steps))), dropped_steps=[],
        prefixes=dict(complete=prompt + "".join(step + "\n" for step in steps)
                      + answer_header + "\n"),
    )


def score_maze(case, text):
    line = text.split("\n", 1)[0].strip()
    parsed = (
        re.fullmatch(r"\(\s*\d+\s*,\s*\d+\s*\)(?:\s+\(\s*\d+\s*,\s*\d+\s*\))*", line)
        is not None
    )
    valid = bool(parsed and maze.score(case["target"], line)["correct"])
    return dict(
        parsed=parsed,
        correct=valid,
        optimal=valid and len(re.findall(r"\(", line)) == case["target"]["shortest_nodes"],
    )


def prepare(task, questions, dest):
    low, _, high, _ = BINS[task]
    rows = (q for q in records(questions) if low <= q["horizon"] < high)
    if task == "quickselect":
        rows = map(quickselect_case, rows)
    elif task == "maze":
        rows = map(maze_complete_case, rows)
    write_records(dest, rows)


def span_positions(text, offsets, start, end, description):
    """Keep content tokens; allow surrounding whitespace, never other content."""
    positions = []
    for position, (left, right) in enumerate(offsets):
        if right <= start or left >= end:
            continue
        if not text[max(left, start):min(right, end)].strip():
            continue  # A pure newline/space is not part of the scored content.
        outside = text[left:start] if left < start else ""
        outside += text[end:right] if right > end else ""
        if outside.strip():
            raise ValueError(
                f"{description}: token {position} crosses content boundary: "
                f"{text[left:right]!r} at [{left}, {right}), span [{start}, {end})"
            )
        positions.append(position)
    if not positions or positions[0] == 0:
        raise ValueError(f"{description}: no predictable content tokens")
    return positions


def encode_question(question, tokenizer, max_model_len):
    prompt, steps, _ = gsm.render(question)
    text = prompt if prompt.endswith("\n") else prompt + "\n"
    lines = []
    for step_index, step_text in enumerate(steps):
        result = re.search(r"=\s*([+-]?\d+)\s*$", step_text)
        if not result or "\n" in step_text:
            raise ValueError(f"{question['id']}, step {step_index}: invalid gold line {step_text!r}")
        start = len(text)
        lines.append(
            dict(
                step_index=step_index,
                text=step_text,
                result_value=int(result[1]),
                line_span=(start, start + len(step_text)),
                result_span=(start + result.start(1), start + result.end(1)),
            )
        )
        text += step_text + "\n"
    encoded = tokenizer(text, add_special_tokens=True, return_offsets_mapping=True)
    input_ids, offsets = encoded["input_ids"], encoded["offset_mapping"]
    if len(input_ids) > max_model_len:
        raise ValueError(f"{question['id']}: {len(input_ids)} tokens exceed max_model_len={max_model_len}")
    for line in lines:
        description = f"{question['id']}, step {line['step_index']}"
        line["line_positions"] = span_positions(text, offsets, *line.pop("line_span"), description)
        line["result_positions"] = span_positions(text, offsets, *line.pop("result_span"), description)
    return dict(
        id=question["id"],
        horizon=question["horizon"],
        input_ids=input_ids,
        lines=lines,
    )


def token_errors(input_ids, predicted_ids, positions):
    # Logits at j-1 predict token j. Earlier mistakes do not enter the input.
    return [
        dict(position=j, target_id=input_ids[j], predicted_id=predicted_ids[j - 1])
        for j in positions
        if predicted_ids[j - 1] != input_ids[j]
    ]


def score_question(question, predicted_ids):
    lines = []
    for line in question["lines"]:
        errors = token_errors(question["input_ids"], predicted_ids, line["line_positions"])
        result_errors = token_errors(question["input_ids"], predicted_ids, line["result_positions"])
        lines.append(
            dict(
                step_index=line["step_index"],
                text=line["text"],
                result_value=line["result_value"],
                number_of_steps=len(question["lines"]),
                relative_position=(line["step_index"] + 1) / len(question["lines"]),
                prefix_tokens=line["line_positions"][0],
                result_prefix_tokens=line["result_positions"][0],
                line_correct=not errors,
                result_correct=not result_errors,
                errors=errors,
                result_errors=result_errors,
            )
        )
    return dict(
        id=question["id"],
        horizon=question["horizon"],
        input_length=len(question["input_ids"]),
        lines=lines,
    )


def score_batch(model, pad_token_id, questions):
    import torch

    lengths = [len(question["input_ids"]) for question in questions]
    input_ids = torch.full(
        (len(questions), max(lengths)), pad_token_id, dtype=torch.long, device=model.device
    )
    attention_mask = torch.zeros_like(input_ids)
    for row, question in enumerate(questions):
        input_ids[row, :lengths[row]] = torch.tensor(question["input_ids"], device=model.device)
        attention_mask[row, :lengths[row]] = 1
    with torch.inference_mode():
        logits = model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False).logits
        predicted_ids = logits[:, :-1].argmax(dim=-1).cpu().tolist()
    return [
        score_question(question, predictions)
        for question, predictions in zip(questions, predicted_ids)
    ]


H_EDGES = [16, 26, 31, 36, 41, 46, 51, 56, 61]


def bins(values, edges=H_EDGES):
    return pd.cut(values, edges, right=False,
                  labels=[f"[{a},{b})" for a, b in zip(edges[:-1], edges[1:])])


def node_references(expression):
    if expression["op"] == "ref":
        return [expression["node_id"]]
    return [node for child in expression.get("args", []) for node in node_references(child)]


def addition_of_refs(expression):
    if expression["op"] == "ref":
        return True
    return expression["op"] == "add" and all(addition_of_refs(child) for child in expression["args"])


def step_scores(frame, groups):
    scores = frame.groupby(groups, observed=True).agg(
        steps=("id", "size"), questions=("id", "nunique"),
        correct=("result_correct", "sum")).reset_index()
    scores["accuracy"] = 100 * scores.correct / scores.steps
    return scores


def gold_step_rows(result, question):
    # These positions were computed by THIS run's tokenizer during scoring.
    positions = {line["step_index"]: line["result_prefix_tokens"] for line in result["lines"]}
    definitions, last_references = {}, {}
    for line, step in zip(result["lines"], question["steps"]):
        index = line["step_index"]
        expression = step["expression"]
        refs = set(node_references(expression))
        row = dict(id=result["id"], horizon=question["horizon"], step=index,
                   context=positions[index], relative_position=line["relative_position"],
                   result_correct=line["result_correct"], line_correct=line["line_correct"],
                   operation=expression["op"], dependencies=len(refs), distance=np.nan, step_distance=np.nan,
                   referenced=False, pure_addition=False)
        if expression["op"] != "ref" and refs and refs <= definitions.keys():
            defining_step = min(definitions[ref] for ref in refs)
            farthest = min(refs, key=lambda ref: definitions[ref])
            row.update(distance=positions[index] - positions[defining_step],
                       step_distance=index - defining_step,
                       referenced=last_references.get(farthest, -1) > defining_step,
                       pure_addition=addition_of_refs(expression))
        yield row
        for ref in refs:
            last_references[ref] = index
        definitions[step["node_id"]] = index


def distance_tables(gold):
    tables = {}
    distances = gold[gold.distance.notna()].copy()
    distances["distance_h_bin"] = bins(distances.horizon, [16, 26, 36, 46, 56, 61])
    tails = []
    for _, selected in distances.groupby("distance_h_bin", observed=True):
        ordered = selected.sort_values(["distance", "id", "step"])
        for percent in (10, 20, 50):
            n = len(ordered) * percent // 100
            tails.extend([ordered.head(n).assign(percent=percent, tail="shortest"),
                          ordered.tail(n).assign(percent=percent, tail="longest")])
    tails = pd.concat(tails, ignore_index=True)
    groups = ["percent", "distance_h_bin", "tail"]
    tables["distance_tails"] = step_scores(tails, groups).merge(
        tails.groupby(groups, observed=True)[["distance", "step_distance", "context"]].mean().reset_index(), on=groups)
    tables["distance_references"] = step_scores(tails, groups + ["referenced"])

    addition = distances.query("pure_addition and horizon >= 26 and dependencies in [2, 3, 4]").copy()
    addition["distance_bin"] = np.select([addition.distance < 200, addition.distance <= 600], ["<200", "200–600"], default=">600")
    addition["context_bin"] = pd.cut(addition.context, [0, 800, 1600, np.inf], right=False,
                                     labels=["<800", "800–1599", ">=1600"])
    for name, groups in (("addition_distance", ["distance_bin"]),
                         ("addition_dependencies", ["dependencies"]),
                         ("addition_distance_dependencies", ["distance_bin", "dependencies"]),
                         ("addition_context_dependencies", ["context_bin", "dependencies"])):
        tables[name] = step_scores(addition, groups)
    return tables, addition


def gsm_tables(cases, predictions):
    # Only score predictions for the requested questions.
    questions = {q["id"]: {"steps": q["steps"], "horizon": q["horizon"]} for q in records(cases)}
    steps = []
    for r in records(predictions):
        if r["id"] in questions:
            q = questions[r["id"]]
            steps.extend(gold_step_rows(r, q))
    frame = pd.DataFrame(steps)
    calc = frame[frame.operation.isin(["add", "sub", "mul"])].copy()
    calc["context_bin"] = calc.context // 200 * 200
    calc["position_bin"] = pd.cut(calc.relative_position, [0, .2, .4, .6, .8, 1], include_lowest=True)
    tables, _ = distance_tables(calc)
    for name, data, groups in [
        ("arithmetic", calc, []), ("operations", frame, ["operation"]),
        ("all_steps", frame, []), ("context", calc, ["context_bin"]),
        ("position", calc, ["position_bin"]),
    ]:
        table = summarize(data, "gsm", groups, steps=("id", "size"), questions=("id", "nunique"),
                          correct=("result_correct", "sum"))
        table["accuracy"] = 100 * table.correct / table.steps
        tables[name] = table
    return tables


def quickselect_tables(cases, predictions):
    meta = {c["id"]: {k: c[k] for k in ("round", "rounds", "later", "partition_length")} for c in records(cases)}
    rows = []
    for r in records(predictions):
        qid = r["question_id"]
        rows.append(dict(id=qid, horizon=r["horizon"], **meta[qid], **r["greedy"]))
    frame = pd.DataFrame(rows)
    frame["can_skip"] = frame.later > 0
    for status in ("direct", "skip", "unmatched", "unparsed"):
        frame[status] = frame.status == status
    tables = {"questions": frame}
    for name, groups in [("alignment", []), ("later_opportunities", ["later"])]:
        cols = ("direct", "skip", "unmatched", "unparsed", "can_skip", "correct")
        counts = summarize(frame, "quickselect", groups, questions=("id", "size"), **{k: (k, "sum") for k in cols})
        counts["direct_rate"] = counts.direct / counts.questions
        counts["allowed_rate"] = counts.correct / counts.questions
        counts["skip_given_opportunity"] = counts.skip / counts.can_skip.where(counts.can_skip > 0)
        tables[name] = counts
    return tables


def maze_tables(cases, predictions):
    ids = {c["id"] for c in records(cases)}
    rows = [dict(id=r["question_id"], horizon=r["horizon"], valid=r["greedy"]["correct"],
                 optimal=r["greedy"]["optimal"], truncated=r["greedy"]["truncated"])
            for r in records(predictions) if r["question_id"] in ids and r["condition"] == "complete"]
    frame = pd.DataFrame(rows)
    cols = ["valid", "optimal", "truncated"]
    totals = summarize(frame, "maze", [], questions=("id", "size"), **{k: (k, "sum") for k in cols})
    totals["valid_rate"] = totals.valid / totals.questions
    totals["optimal_rate"] = totals.optimal / totals.questions
    return {"questions": frame, "paths": totals}


def save_tables(task, cases, predictions, output):
    if task == "gsm":
        tables = gsm_tables(cases, predictions)
    elif task == "quickselect":
        tables = quickselect_tables(cases, predictions)
    else:
        tables = maze_tables(cases, predictions)
    output.mkdir(parents=True, exist_ok=True)
    for name, table in tables.items():
        table.to_csv(output / f"{name}.csv", index=False)


def generate_prefixes(config, scorer):
    from reasoning.evaluate import configure_vllm_devices

    configure_vllm_devices()
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams
    tokenizer = AutoTokenizer.from_pretrained(config["checkpoint"])
    engine = LLM(model=config["checkpoint"], dtype="bfloat16", max_model_len=config["max_model_len"],
                 seed=42, gpu_memory_utilization=.85)
    requests = [(case, condition) for case in records(config["cases"]) for condition in config["conditions"]]
    params = SamplingParams(n=1, temperature=0, top_p=1, top_k=-1, stop=["\n"],
                            max_tokens=config["max_new_tokens"], seed=42)
    for start in range(0, len(requests), config["batch_size"]):
        batch = requests[start:start + config["batch_size"]]
        prompts = [dict(prompt_token_ids=tokenizer.encode(case["prefixes"][condition], add_special_tokens=True))
                   for case, condition in batch]
        outputs = engine.generate(prompts, params, use_tqdm=False)
        for (case, condition), output in zip(batch, outputs):
            answer = output.outputs[0]
            yield dict(id=f"{case['id']}/{condition}", question_id=case["id"], horizon=case["horizon"],
                       condition=condition, target_step=case["target_step"], dropped_steps=case["dropped_steps"],
                       greedy=dict(text=answer.text, truncated=answer.finish_reason == "length", **scorer(case, answer.text)))


def load_model(config, device):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(config["checkpoint"], use_fast=True)
    tokenizer.pad_token = tokenizer.eos_token if tokenizer.pad_token_id is None else tokenizer.pad_token
    torch.backends.cuda.enable_cudnn_sdp(False)
    model = AutoModelForCausalLM.from_pretrained(
        config["checkpoint"], attn_implementation="sdpa",
        torch_dtype=torch.bfloat16 if device.startswith("cuda") else torch.float32,
    ).to(device).eval().requires_grad_(False)
    return model, tokenizer


def write_scores(config, filename, results):
    output = Path(config["output_dir"])
    output.mkdir(parents=True, exist_ok=True)
    with (output / filename).open("w") as stream:
        for i, result in enumerate(results, 1):
            stream.write(json.dumps(result) + "\n")
            if i % 100 == 0:
                print(f"{i} questions", flush=True)
    (output / "settings.json").write_text(json.dumps(config, indent=2) + "\n")


def score_gsm(config):
    model, tokenizer = load_model(config, "cuda")
    questions = iter(records(config["data"]))
    while batch := list(islice(questions, config["batch_size"])):
        encoded = [encode_question(q, tokenizer, config["max_model_len"]) for q in batch]
        yield from score_batch(model, tokenizer.pad_token_id, encoded)


def main():
    cli = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = cli.add_subparsers(dest="command", required=True)
    prep = commands.add_parser("prepare")
    prep.add_argument("task", choices=BINS)
    prep.add_argument("questions", type=Path)
    prep.add_argument("cases", type=Path, help="frozen .jsonl.gz file")
    run = commands.add_parser("run")
    summary = commands.add_parser("summarize")
    for parser in [run, summary]:
        parser.add_argument("task", choices=BINS)
        parser.add_argument("cases", type=Path)
        parser.add_argument("checkpoint" if parser is run else "predictions", type=Path)
        parser.add_argument("output", type=Path)
    args = cli.parse_args()
    if args.command == "prepare":
        prepare(args.task, args.questions, args.cases)
        return
    if args.command == "run":
        config = dict(task=args.task, checkpoint=str(args.checkpoint), output_dir=str(args.output))
        if args.task == "gsm":
            config.update(analysis="gold", data=str(args.cases), batch_size=1, max_model_len=4096)
            write_scores(config, "questions.jsonl", score_gsm(config))
            predictions = args.output / "questions.jsonl"
        else:
            config.update(analysis="prefix", cases=str(args.cases), conditions=["complete"],
                          batch_size=8, max_model_len=16384 if args.task == "maze" else 8192, max_new_tokens=1024)
            scorer = score_q if args.task == "quickselect" else score_maze
            write_scores(config, "predictions.jsonl", generate_prefixes(config, scorer))
            predictions = args.output / "predictions.jsonl"
    else:
        predictions = args.predictions
    save_tables(args.task, args.cases, predictions, args.output)


if __name__ == "__main__":
    main()
