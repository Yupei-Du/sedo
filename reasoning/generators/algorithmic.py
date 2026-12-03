"""Generate one candidate using the paper sampling protocol."""
from __future__ import annotations

import hashlib
import random

from reasoning.store import seed_for
from reasoning.tasks import TASKS, maze, quickselect

SEED = 42

GENERATION_NAMESPACE = "algorithmic_test"

K_BINS = [(16, 24), (24, 32), (32, 40), (40, 48)]

MAZE = dict(size=25, wall_density_min=0.30, wall_density_max=0.50, min_path_nodes=25)

QUICKSELECT = dict(size=64, value_low=100, value_high=1000)

REFERENCE_SEARCHES = 8


def question_key(task, row):
    """Identify the same problem independently of its row ID."""
    return hashlib.sha256(TASKS[task].identity(row).encode()).hexdigest()


def generate_candidate(shard, candidate_index):
    generation_seed = seed_for(SEED, GENERATION_NAMESPACE, shard["name"], candidate_index)
    rng = random.Random(generation_seed)
    if shard["task"] == "maze":
        size = MAZE["size"]
        cells = list(range(size * size))
        rng.shuffle(cells)
        wall_count = rng.randint(int(size * size * MAZE["wall_density_min"]),
                                 int(size * size * MAZE["wall_density_max"]))
        free_cells = cells[wall_count:]
        rng.shuffle(free_cells)
        problem = dict(size=size, start=[free_cells[0] % size, free_cells[0] // size],
                       goal=[free_cells[1] % size, free_cells[1] // size],
                       walls=[[cell % size, cell // size] for cell in sorted(cells[:wall_count])])
        try:
            steps, answer = maze.astar_trace(problem, rng=None, deterministic=True)
        except ValueError as error:
            if str(error) != "stored maze is not solvable":
                raise
            return None, "unsolvable"
        if len(answer) < MAZE["min_path_nodes"]:
            return None, "short_path"
        reference_seed = seed_for(SEED, "maze_test_reference", maze.maze_hash(problem))
        horizon = maze.reference_horizon(problem, seed=reference_seed, samples=REFERENCE_SEARCHES)
        provenance = dict(reference_seed=reference_seed, teacher_search_steps=len(steps))
    else:
        values = rng.sample(range(QUICKSELECT["value_low"], QUICKSELECT["value_high"]), QUICKSELECT["size"])
        k = rng.randrange(*shard["k_bin"])
        problem = dict(values=values, k=k)
        trace = quickselect.stable_quickselect_trace(values, k)
        steps = trace["events"][1:-1]
        answer = dict(value=trace["answer"], array=trace["terminal_array"])
        horizon = trace["operation_horizon"]
        provenance = dict(partition_depth=trace["partition_depth"])
    if not shard["h_low"] <= horizon < shard["h_high"]:
        return None, "outside_bin"
    row = dict(problem=problem, steps=steps, answer=answer, horizon=horizon, provenance=provenance)
    row["id"] = question_key(shard["task"], row)
    provenance.update(generation_seed=generation_seed, shard=shard["name"], candidate_index=candidate_index)
    return row, "accepted"
