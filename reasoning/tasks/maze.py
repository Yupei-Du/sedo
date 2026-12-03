"""Maze structure, exact trace rendering, and path validity."""

import hashlib
import json
import random
import re
import statistics
from heapq import heappop, heappush


def convert(row):
    # Existing evaluation rows already contain the frozen horizon and teacher.
    if "metadata_json" in row:
        metadata = json.loads(row["metadata_json"])
        return dict(
            id=row["maze_id"],
            problem={k: metadata[k] for k in ("size", "start", "goal", "walls")},
            steps=json.loads(row["source_events_json"]),
            answer=metadata["path"],
            horizon=row["reference_search_steps_median"],
            provenance={
                "generation_seed": metadata.get("generation_seed"),
                "reference_seed": metadata.get("reference_seed"),
            },
        )
    problem = {k: row[k] for k in ("size", "start", "goal", "walls")}
    identity = row.get("maze_id") or maze_hash(row)
    trace = (
        row.get("deterministic_trace") or row.get("teacher_trace") or row.get("trace")
    )
    path = row.get("deterministic_path") or row.get("teacher_path") or row.get("plan")
    if trace is None or path is None:
        trace, path = astar_trace(problem, rng=random.Random(42), deterministic=True)
    if row.get("pool_split") in ("val", "validation", "test"):
        horizon = row["reference_search_steps_median"]
        reference_seed = row.get("reference_seed")
    else:
        # Estimate training horizons with a per-question seed.
        reference_seed = stable_int_seed(17, "reference", "train", identity)
        horizon = reference_horizon(row, seed=reference_seed, samples=8)
    return dict(
        id=identity,
        problem=problem,
        steps=trace,
        answer=path,
        horizon=horizon,
        provenance={
            "generation_seed": row.get("generation_seed"),
            "reference_seed": reference_seed,
        },
    )


def render(row):
    problem = row["problem"]
    coord = lambda xy: f"({int(xy[0])},{int(xy[1])})"
    prompt = (
        f"Start: {coord(problem['start'])}\nGoal: {coord(problem['goal'])}\nWalls: "
        + " ".join(map(coord, problem["walls"]))
        + "\n\nTrace:\n"
    )
    steps = [f"{step['action']} {coord(step['pos'])}" for step in row["steps"]]
    if steps:
        steps[-1] += "\n"  # last step owns the blank line before the answer
    return prompt, steps, "Final answer:\n" + " ".join(map(coord, row["answer"]))


def parse_path(text):
    # Read coordinates after the final answer marker, or from the whole response if absent.
    markers = list(re.finditer(r"Final\s+answer\s*:", text))
    suffix = text[markers[-1].end() :] if markers else text
    try:
        points = [
            tuple(map(int, xy))
            for xy in re.findall(r"\(\s*(\d+)\s*,\s*(\d+)\s*\)", suffix)
        ]
    except ValueError:
        return []
    if not points:
        tokens = suffix.replace(",", " ").split()
        i = 0
        while i + 2 < len(tokens):
            if tokens[i].lower() != "plan":
                i += 1
                continue
            try:
                points.append((int(tokens[i + 1]), int(tokens[i + 2])))
            except ValueError:
                return []
            i += 3
    return points


def valid_path(problem, points):
    walls = set(map(tuple, problem["walls"]))
    return bool(points) and (
        points[0] == tuple(problem["start"])
        and points[-1] == tuple(problem["goal"])
        and all(
            0 <= x < problem["size"]
            and 0 <= y < problem["size"]
            and (x, y) not in walls
            for x, y in points
        )
        and all(
            abs(a[0] - b[0]) + abs(a[1] - b[1]) == 1 for a, b in zip(points, points[1:])
        )
    )


def score(row, text):
    points = parse_path(text)
    if not points:
        return dict(correct=False, parsed=False)
    return dict(correct=valid_path(row["problem"], points), parsed=True)


def identity(row):
    problem = row["problem"]
    return json.dumps(
        [problem["size"], problem["start"], problem["goal"], sorted(problem["walls"])]
    )


def astar_trace(problem, *, rng, deterministic=False):
    """Preserve the teacher's neighbor order, tie breaks, and create/close events."""
    size = problem["size"]
    start, goal = tuple(problem["start"]), tuple(problem["goal"])
    walls = set(map(tuple, problem["walls"]))
    frontier, trace = [], []
    distance = {start: 0}
    parent = {start: None}
    closed = set()
    push_count = 0

    def remaining(position):
        return abs(position[0] - goal[0]) + abs(position[1] - goal[1])

    def push(position, cost):
        nonlocal push_count
        estimate = remaining(position)
        tie = position[1] * size + position[0] if deterministic else rng.random()
        heappush(frontier, (cost + estimate, tie, push_count, position))
        push_count += 1
        trace.append(dict(action="create", pos=list(position), g=cost, h=estimate))

    push(start, 0)
    while frontier:
        _, _, _, current = heappop(frontier)
        if current in closed:
            continue
        closed.add(current)
        trace.append(
            dict(
                action="close",
                pos=list(current),
                g=distance[current],
                h=remaining(current),
            )
        )
        if current == goal:
            path = []
            while current is not None:
                path.append(list(current))
                current = parent[current]
            return trace, path[::-1]
        neighbors = []
        for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            neighbor = (current[0] + dx, current[1] + dy)
            if (
                0 <= neighbor[0] < size
                and 0 <= neighbor[1] < size
                and neighbor not in walls
            ):
                neighbors.append(neighbor)
        if not deterministic:
            rng.shuffle(neighbors)
        for neighbor in neighbors:
            cost = distance[current] + 1
            if cost >= distance.get(neighbor, float("inf")):
                continue
            distance[neighbor] = cost
            parent[neighbor] = current
            push(neighbor, cost)
    raise ValueError("stored maze is not solvable")


def stable_int_seed(*parts):
    seed_text = json.dumps(parts, sort_keys=True, separators=(",", ":"), default=str)
    return int(hashlib.sha256(seed_text.encode()).hexdigest()[:16], 16) % (2**31)


def maze_hash(row):
    problem = dict(
        size=int(row["size"]),
        start=list(map(int, row["start"])),
        goal=list(map(int, row["goal"])),
        walls=sorted([int(x), int(y)] for x, y in row["walls"]),
    )
    return hashlib.sha256(
        json.dumps(problem, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def reference_horizon(problem, *, seed, samples=8):
    search_steps = []
    for sample in range(samples):
        trace, _ = astar_trace(
            problem, rng=random.Random(stable_int_seed(seed, "reference_astar", sample))
        )
        search_steps.append(len(trace))
    return float(statistics.median(search_steps))
