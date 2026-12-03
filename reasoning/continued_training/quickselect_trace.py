"""Parse generated Quickselect steps and terminal states."""
from __future__ import annotations

import re

FINAL_PATTERN = re.compile(r"^A\s+(-?\d+)\s*\|\s*(.*?)\s*$")

Q_PATTERN = re.compile(r"^Q\s+(-?\d+)\s+(\d+):(\d+)\s*\|\s*(.*?)\s*$")

OPERATION_PATTERN = re.compile(r"^([LR])\s+(-?\d+)\s*$")

def _event(kind, text, **metadata):
    return {"kind": str(kind), "text": str(text), **metadata}

def _parse_integer_array(text):
    try:
        return [int(value) for value in str(text).split()]
    except ValueError:
        return None

def parse_quickselect_trace(completion):
    """Parse a model-produced Q/L/R/A completion without validating its algorithm."""
    events = []
    errors = []
    saw_answer = False
    for line_index, raw_line in enumerate(str(completion or "").splitlines()):
        text = raw_line.strip()
        if not text:
            continue
        if saw_answer:
            errors.append(f"line_after_answer:{line_index}")
            continue

        operation = OPERATION_PATTERN.fullmatch(text)
        if operation is not None:
            events.append(
                _event(
                    operation.group(1),
                    text,
                    value=int(operation.group(2)),
                )
            )
            continue

        state = Q_PATTERN.fullmatch(text)
        if state is not None:
            values = _parse_integer_array(state.group(4))
            if values is None:
                errors.append(f"invalid_q_array:{line_index}")
                continue
            events.append(
                _event(
                    "Q",
                    text,
                    k=int(state.group(1)),
                    lo=int(state.group(2)),
                    hi=int(state.group(3)),
                    values=values,
                )
            )
            continue

        answer = FINAL_PATTERN.fullmatch(text)
        if answer is not None:
            values = _parse_integer_array(answer.group(2))
            if values is None:
                errors.append(f"invalid_a_array:{line_index}")
                continue
            events.append(
                _event(
                    "A",
                    text,
                    value=int(answer.group(1)),
                    values=values,
                )
            )
            saw_answer = True
            continue

        errors.append(f"unknown_line:{line_index}")

    operation_count = sum(event["kind"] in {"L", "R"} for event in events)
    valid = (
        not errors
        and bool(events)
        and events[-1]["kind"] == "A"
        and sum(event["kind"] == "A" for event in events) == 1
    )
    return {
        "valid": bool(valid),
        "events": events,
        "errors": errors,
        "operation_count": int(operation_count),
    }
