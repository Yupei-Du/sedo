"""Stable Quickselect: preserve trace targets, score the answer and terminal array."""

import hashlib
import json
import random
import re
from pathlib import Path

INSTRUCTION = """Run stable Quickselect on the array below to select zero-based rank k.
For an active state `Q k lo:hi | array`, use array[hi-1] as the pivot and scan
array[lo:hi-1] from left to right. `L x` means x goes left of the pivot and
`R x` means x goes right of it. After a partition, `Q` shows the next active
range and the complete updated array. Intermediate trace events may be omitted.
Always finish with `A value | array`, including the complete terminal array.
"""


def convert(row):
    values = row["values"] if "values" in row else row["input_values"]
    trace = stable_quickselect_trace(values, row["k"])
    if "expected_answer" in row:
        if (
            trace["answer"] != row["expected_answer"]
            or trace["terminal_array"] != row["expected_terminal_array"]
            or trace["operation_horizon"] != row["operation_horizon"]
        ):
            raise ValueError(
                f"{row['source_id']}: evaluation teacher differs from stored target"
            )
    return dict(
        id=row["source_id"],
        problem={"values": values, "k": row["k"]},
        steps=trace["events"][1:-1],
        answer={"value": trace["answer"], "array": trace["terminal_array"]},
        horizon=trace["operation_horizon"],
        provenance={"generation_seed": row.get("generation_seed")},
    )


def render(row):
    problem = row["problem"]
    prompt = (
        INSTRUCTION
        + f"\nQ {problem['k']} 0:{len(problem['values'])} | "
        + " ".join(map(str, problem["values"]))
        + "\n"
    )
    steps = [step["text"] for step in row["steps"]]
    answer = f"A {row['answer']['value']} | " + " ".join(
        map(str, row["answer"]["array"])
    )
    return prompt, steps, answer


def score(row, text):
    result = dict(correct=False, parsed=False, strict_correct=False)
    markers = list(re.finditer(r"(?<!\S)A(?=\s|$)", text))
    if not markers:
        return result
    answer_line = text[markers[-1].start() :].splitlines()[0]
    answer_match = re.match(r"A[ \t]+([+-]?\d+)[ \t]*\|", answer_line)
    if answer_match is None:
        return result
    try:
        answer_value = int(answer_match.group(1))
    except ValueError:
        return result
    result.update(parsed=True, correct=answer_value == row["answer"]["value"])
    array_text = answer_line[answer_match.end() :].strip()
    if not re.fullmatch(r"[+-]?\d+(?:[ \t]+[+-]?\d+)*", array_text):
        return result
    try:
        terminal_array = [int(value) for value in array_text.split()]
    except ValueError:
        return result
    result["strict_correct"] = (
        result["correct"] and terminal_array == row["answer"]["array"]
    )
    return result


def identity(row):
    return str((tuple(row["problem"]["values"]), row["problem"]["k"]))


def stable_int_seed(*parts):
    seed_bytes = "\0".join(str(part) for part in parts).encode("utf-8")
    return int.from_bytes(hashlib.sha256(seed_bytes).digest()[:8], "big")


def render_q_event(k, active_start, active_end, values):
    array = " ".join(str(value) for value in values)
    return f"Q {k} {active_start}:{active_end} | {array}"


def stable_quickselect_trace(values, k):
    values = [int(value) for value in values]
    k = int(k)
    if not values:
        raise ValueError("Quickselect requires a non-empty array")
    if len(set(values)) != len(values):
        raise ValueError("Quickselect values must be unique")
    if not 0 <= k < len(values):
        raise ValueError(f"rank k={k} is outside array length {len(values)}")

    state = list(values)
    active_start = 0
    active_end = len(state)
    events = [
        dict(
            kind="Q",
            text=render_q_event(k, active_start, active_end, state),
            k=k,
            lo=active_start,
            hi=active_end,
            values=list(state),
            round=0,
        )
    ]
    operation_horizon = 0
    partition_depth = 0

    while active_end - active_start > 1:
        pivot = state[active_end - 1]
        left = []
        right = []
        for scan_index, value in enumerate(
            state[active_start : active_end - 1], start=active_start
        ):
            kind = "L" if value < pivot else "R"
            (left if kind == "L" else right).append(value)
            events.append(
                dict(
                    kind=kind,
                    text=f"{kind} {value}",
                    value=value,
                    pivot=pivot,
                    scan_index=scan_index,
                    round=partition_depth,
                )
            )
            operation_horizon += 1

        state[active_start:active_end] = [*left, pivot, *right]
        pivot_index = active_start + len(left)
        partition_depth += 1
        if k == pivot_index:
            break

        if k < pivot_index:
            active_end = pivot_index
        else:
            active_start = pivot_index + 1
        events.append(
            dict(
                kind="Q",
                text=render_q_event(k, active_start, active_end, state),
                k=k,
                lo=active_start,
                hi=active_end,
                values=list(state),
                round=partition_depth,
            )
        )

    events.append(
        dict(
            kind="A",
            text=f"A {state[k]} | " + " ".join(map(str, state)),
            value=state[k],
            values=list(state),
            round=partition_depth,
        )
    )
    if state[k] != sorted(values)[k]:
        raise AssertionError("stable Quickselect produced the wrong selected value")
    return {
        "events": events,
        "terminal_array": state,
        "answer": state[k],
        "operation_horizon": operation_horizon,
        "partition_depth": partition_depth,
    }


def generate_source_shard(path, config):
    """Generate missing candidate rows in sampling order."""
    path = Path(path)
    if path.exists():
        return
    expected_rows = int(config["rows"])
    seed = stable_int_seed(
        "quickselect-transition-pilot-v1",
        config["seed"],
        config["split"],
        config["h_low"],
        config["h_high"],
        config["k_low"],
        config["k_high"],
        config["chunk_index"],
    )
    rng = random.Random(seed)
    universe = range(int(config["value_low"]), int(config["value_high"]))
    rows = []
    attempts = 0
    max_attempts = max(100_000, expected_rows * 10_000)
    while len(rows) < expected_rows:
        attempts += 1
        if attempts > max_attempts:
            raise RuntimeError(
                f"could not fill {path}: accepted={len(rows)}/{expected_rows}, "
                f"H=[{config['h_low']},{config['h_high']})"
            )
        values = rng.sample(universe, int(config["n"]))
        k = rng.randrange(int(config["k_low"]), int(config["k_high"]))
        trace = stable_quickselect_trace(values, k)
        horizon = int(trace["operation_horizon"])
        if not int(config["h_low"]) <= horizon < int(config["h_high"]):
            continue
        source_id = hashlib.sha256(
            json.dumps(
                {"values": values, "k": k}, sort_keys=True, separators=(",", ":")
            ).encode("utf-8")
        ).hexdigest()[:24]
        rows.append(
            {
                "source_id": source_id,
                "values": values,
                "k": k,
                "operation_horizon": horizon,
                "partition_depth": int(trace["partition_depth"]),
                "answer": int(trace["answer"]),
                "terminal_array": trace["terminal_array"],
                "difficulty": f"h{config['h_low']:03d}_{config['h_high']:03d}",
                "h_low": int(config["h_low"]),
                "h_high": int(config["h_high"]),
                "k_low": int(config["k_low"]),
                "k_high": int(config["k_high"]),
            }
        )

    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    with temporary.open("w") as stream:
        for row in rows:
            stream.write(json.dumps(row) + "\n")
    temporary.replace(path)
