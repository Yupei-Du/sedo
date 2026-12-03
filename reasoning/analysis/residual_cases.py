"""Generate paired GSM prefixes for the residual-value probe."""
import argparse
from collections import Counter, defaultdict
from contextlib import redirect_stdout
from itertools import count
import json
import os
from pathlib import Path
import random
import re
from tempfile import TemporaryDirectory

from reasoning.generators import gsm_source as gsm
from reasoning.store import records
from reasoning.tasks.gsm import expression_text

VALUES = range(10, 30)
TRAIN = "probe_train"


def references(expr):
    if expr["op"] == "ref":
        return [expr["node_id"]]
    return [ref for arg in expr.get("args", []) for ref in references(arg)]


def targets(record, nodes):
    """Choose computed operands whose first downstream use is an explicit reference."""
    parents = {i: references(nodes[i]["expression"]) for i in record["topological_order"]}
    ancestors = {}
    for i, direct in parents.items():
        ancestors[i] = set(direct).union(*(ancestors[p] for p in direct))
    events = [e["node_id"] for e in record["events"]]
    seen = set()

    def available(i):
        expr = nodes[i]["expression"]
        return i in seen or expr["op"] == "literal" or (expr["op"] == "ref" and available(expr["node_id"]))

    for pos, i in enumerate(events):
        if nodes[i]["expression"]["op"] not in ("literal", "ref") and all(available(p) for p in parents[i]):
            for use in range(pos + 1, len(events)):
                consumer = events[use]
                if i in ancestors[consumer]:
                    refs = parents[consumer]
                    if refs[0] == i and refs.count(i) == 1:
                        yield pos, use, ancestors[i] | {i}
                    break
        seen.add(i)


def numeric_slots(record, upstream_ids, nodes):
    """The generator writes each resampleable literal or coefficient just after 'equals'."""
    slots = {}
    for row in record["statements"]:
        i = row["node_id"]
        if i not in upstream_ids:
            continue
        match = re.search(r" equals (\d+)\b", row["text"])
        if match:
            expr = nodes[i]["expression"]
            number = expr if expr["op"] == "literal" else expr["args"][0]
            if number != {"op": "literal", "value": int(match[1])}:
                raise ValueError(f"number in statement disagrees with expression for {i}")
            a, b = match.span(1)
            slots[i] = (row["text"][:a], row["text"][b:], 2 if expr["op"] == "mul" else 1)
    return slots


def variants(record, tid, rng, excluded):
    nodes = {n["node_id"]: n for n in record["nodes"]}
    choices = list(targets(record, nodes))
    if not choices:
        return
    pos, use, upstream_ids = rng.choice(choices)
    events = [e["node_id"] for e in record["events"]]
    operand, consumer = events[pos], events[use]
    target = {"target_node_id": operand, "consumer_node_id": consumer}
    names = {i: node["name"] for i, node in nodes.items()}
    slots = numeric_slots(record, upstream_ids, nodes)
    assignments = set()
    for attempt in range(128):
        assignment = {i: rng.randint(low, 4) for i, (_, _, low) in slots.items()}
        key = tuple(assignment.values())
        if key in assignments:
            continue
        assignments.add(key)
        expressions, values = {}, {}
        for i in record["topological_order"]:
            expr = nodes[i]["expression"]
            if i in assignment:
                literal = {"op": "literal", "value": assignment[i]}
                expr = literal if expr["op"] == "literal" else dict(expr, args=[literal, *expr["args"][1:]])
            expressions[i] = expr
            values[i] = gsm.evaluate_expression(expr, values)
        value, result = values[operand], values[consumer]
        if value not in VALUES or value == result or not all(1 <= n <= 999 for n in values.values()):
            continue
        if gsm.evaluate_expression(expressions[consumer], {**values, operand: value + 1}) == result:
            continue
        if excluded:
            updated = []
            for i, expr in expressions.items():
                source = nodes[i]["source_operation"]
                if i in assignment and expr["op"] != "literal":
                    source = dict(source, rng_constant=assignment[i])
                updated.append(dict(nodes[i], expression=expr, value=values[i], source_operation=source))
            if gsm.canonical_core_id(dict(record, nodes=updated)) in excluded:
                continue
        statements = [dict(s, text=slots[i][0] + str(assignment[i]) + slots[i][1])
                      if (i := s["node_id"]) in assignment else s for s in record["statements"]]
        prompt = gsm.render_prompt(dict(record, statements=statements))
        lines = [f"{names[i]} = {expression_text(expressions[i], names)} = {values[i]}\n" for i in events[:use]]
        cue = f"{names[consumer]} = {expression_text(expressions[consumer], names)} ="
        present = prompt + "".join(lines) + cue
        omitted = prompt + "".join(lines[:pos] + lines[pos + 1:]) + cue
        if value in map(int, re.findall(r"(?<!\d)-?\d+(?!\d)", omitted)):
            continue
        yield prompt, dict(case_id=f"{tid}-v{attempt}", template_id=tid, assignment=assignment,
                           target=target, value=value, prefixes=[present, omitted])


def select(groups, quotas):
    """Keep evaluation templates distinct and give each at least two training values."""
    rows_by_value = defaultdict(list)
    for group in groups:
        for case in group:
            rows_by_value[case["value"]].append((group, case))
    rare_first = sorted(VALUES, key=lambda v: len(rows_by_value[v]))
    counts = {split: Counter() for split in quotas}
    train_counts = Counter()
    selected = {}

    def add(case, split):
        selected[case["case_id"]] = dict(case, split=split)
        counts[split][case["value"]] += 1
        if split == TRAIN:
            train_counts[case["template_id"]] += 1

    def anchors(group, heldout=None):
        rows = [r for r in group if r is not heldout and counts[TRAIN][r["value"]] < quotas[TRAIN]]
        rows.sort(key=lambda r: counts[TRAIN][r["value"]])
        if rows:
            second = next((r for r in rows if r["value"] != rows[0]["value"]), None)
            if second:
                add(rows[0], TRAIN)
                add(second, TRAIN)
                return True
        return False

    for split in ("probe_val", "probe_test"):
        for value in rare_first:
            for group, case in rows_by_value[value]:
                if counts[split][value] == quotas[split]:
                    break
                if not train_counts[case["template_id"]] and anchors(group, case):
                    add(case, split)
        if any(counts[split][v] < quotas[split] for v in VALUES):
            return None
    for group in groups:
        if not train_counts[group[0]["template_id"]]:
            anchors(group)
    for value in rare_first:
        for group, case in rows_by_value[value]:
            if counts[TRAIN][value] == quotas[TRAIN]:
                break
            if case["case_id"] not in selected and 0 < train_counts[case["template_id"]] < 20:
                add(case, TRAIN)
        if counts[TRAIN][value] < quotas[TRAIN]:
            return None
    return list(selected.values())


def generate(args):
    if args.output.exists() and any(args.output.iterdir()):
        raise ValueError(f"Use an empty output directory: {args.output}")
    train = args.train_questions
    if train is None:
        default = Path("release_data/data/gsm/train.jsonl.gz")
        train = default if default.is_file() else None
    excluded = {q["problem"]["core_id"] for q in records(train)} if train else set()
    quotas = dict(probe_train=args.train_per_value, probe_val=args.heldout_per_value, probe_test=args.heldout_per_value)
    templates, groups, seen = {}, [], set()
    rng = random.Random(args.seed)
    gsm.locate_upstream_realistic_dir(args.upstream)
    with open(os.devnull, "w") as quiet:
        for idx in count():
            try:
                with redirect_stdout(quiet):
                    record = gsm.generate_upstream_record(
                        args.upstream, candidate_id=idx, generation_seed=rng.randrange(2**32),
                        split="probe", op_max=10 + idx // 3 % 11, template=gsm.TEMPLATES[idx % 3])
            except (ValueError, AssertionError, ZeroDivisionError):
                continue
            if not gsm.record_meets_constraints(record, w_min=16, w_max=25)[0]:
                continue
            tid = f"template-{idx}"
            group = []
            for prompt, case in variants(record, tid, rng, excluded):
                texts = (prompt, *case["prefixes"])
                if any(text in seen for text in texts):
                    continue
                seen.update(texts)
                group.append(case)
            if len({c["value"] for c in group}) < 2:
                continue
            rng.shuffle(group)
            groups.append(group)
            order = record["topological_order"]
            graph = dict(topological_order=order, nodes=[dict(node_id=n["node_id"], expression=n["expression"])
                         for n in record["nodes"] if n["answer_relevant"]])
            templates[tid] = dict(template_id=tid, record=graph)
            if len(groups) % 50 == 0:
                selected = select(groups, quotas)
                if selected is not None:
                    break
                if len(groups) % 250 == 0:
                    print(f"{len(groups)} candidate templates", flush=True)
    used = {c["template_id"] for c in selected}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output.parent) as tmp:
        tmp = Path(tmp)
        for name, rows in (("templates", (t for k, t in templates.items() if k in used)), ("cases", selected)):
            with (tmp / f"{name}.jsonl").open("w") as f:
                for row in rows:
                    f.write(json.dumps(row) + "\n")
        tmp.replace(args.output)
    print(f"{len(selected)} paired cases, {len(used)} templates in {args.output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upstream", type=Path, default=Path("../gsm_infinite"))
    parser.add_argument("--output", type=Path, default=Path("release_data/analysis/residual"))
    parser.add_argument("--train-questions", type=Path, help="Exclude questions used to train the backbone")
    parser.add_argument("--seed", type=int, default=43)
    parser.add_argument("--train-per-value", type=int, default=1000)
    parser.add_argument("--heldout-per-value", type=int, default=25, help="Cases per value in each of validation and test")
    args = parser.parse_args()
    if args.heldout_per_value < 1 or args.train_per_value < 4 * args.heldout_per_value:
        parser.error("each held-out case needs two training anchors; use --train-per-value >= 4 * --heldout-per-value")
    generate(args)


if __name__ == "__main__":
    main()
