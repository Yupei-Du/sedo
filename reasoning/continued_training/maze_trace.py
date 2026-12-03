"""Verify generated Maze solutions."""
from __future__ import annotations

import re

from dataclasses import dataclass

MAZE_EVENT_RE = re.compile(
    r"^(create|close)\s+\(\s*(\d+)\s*,\s*(\d+)\s*\)"
    r"(?:\s+g=(\d+)\s+h=(\d+))?\s*$"
)

MAZE_COORD_RE = re.compile(r"\(\s*(\d+)\s*,\s*(\d+)\s*\)")

@dataclass(frozen=True)
class ParsedMazeCompletion:
    events: tuple[dict, ...]
    answer: str
    unknown_lines: tuple[str, ...]

    @property
    def valid_trace(self):
        return bool(self.events) and not self.unknown_lines

def parse_maze_answer(answer):
    return [[int(x), int(y)] for x, y in MAZE_COORD_RE.findall(str(answer))]

def parse_maze_completion(completion):
    text = "" if completion is None else str(completion)
    if "Final answer:" not in text:
        return ParsedMazeCompletion(events=(), answer="", unknown_lines=("missing Final answer marker",))
    trace_text, answer = text.rsplit("Final answer:", 1)
    events = []
    unknown = []
    for line in trace_text.splitlines():
        line = line.strip()
        if not line:
            continue
        match = MAZE_EVENT_RE.fullmatch(line)
        if match is None:
            unknown.append(line)
            continue
        action, x, y, g, h = match.groups()
        event = {
            "type": f"maze_{action}",
            "action": action,
            "pos": [int(x), int(y)],
            "step_index": len(events),
            "text": f"{action} ({int(x)},{int(y)})",
        }
        if g is not None:
            event["g"] = int(g)
            event["h"] = int(h)
            event["text"] += f" g={int(g)} h={int(h)}"
        events.append(event)
    return ParsedMazeCompletion(events=tuple(events), answer=answer.strip(), unknown_lines=tuple(unknown))

def maze_trace_domain_diagnostics(parsed, metadata):
    size = int(metadata["size"])
    walls = {tuple(int(value) for value in point) for point in metadata["walls"]}
    invalid = []
    for index, event in enumerate(parsed.events):
        point = tuple(int(value) for value in event["pos"])
        if not (0 <= point[0] < size and 0 <= point[1] < size):
            invalid.append({"event_index": index, "pos": list(point), "reason": "out_of_bounds"})
        elif point in walls:
            invalid.append({"event_index": index, "pos": list(point), "reason": "wall"})
    return {"valid": not invalid, "invalid_events": invalid}
