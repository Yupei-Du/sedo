"""Generate one candidate using the paper sampling protocol."""
from __future__ import annotations

import inspect
import random
import string
from functools import cache
from itertools import count

from reasoning.store import seed_for
from .gsm_source import generate_upstream_record, load_upstream_forward_generator, record_meets_constraints

HORIZONS = list(range(16, 61))

TEMPLATES = ["crazy_zootopia", "teachers_in_school", "movie_festival_awards"]

SEED = 42

GENERATION_NAMESPACE = "gsm_test"

GENERATION = dict(ip_max=20, number_range=5, d=2)

CONSTRAINTS = dict(min_m=8, min_d=6, min_implicit_events=1, max_abs_value=999)

GENERATOR_BUDGETS = {
    (16, 26): list(range(10, 21)), (26, 31): [20, 24],
    (31, 36): [24, 28], (36, 41): [28, 32], (41, 46): [32, 36],
    (46, 51): [36, 40], (51, 56): [40, 44], (56, 61): [44, 48],
}


def solution_names():
    """Keep upstream's first 52 choices, then provide unlimited distinct names."""
    letters = list(string.ascii_uppercase + string.ascii_lowercase)
    while letters:
        name = random.choice(letters)
        letters.remove(name)
        yield name
    for index in count(1):
        yield f"v{index}"


@cache
def prepare_generator(upstream_root):
    """Apply two small runtime fixes without changing the upstream checkout."""
    module = load_upstream_forward_generator(upstream_root)

    # Replace only naming in the upstream function; keep its arithmetic.
    source = inspect.getsource(module.solution_in_text)
    lines = []
    for line in source.splitlines():
        if line.strip().startswith("ch = ["):
            lines.append("    names = solution_names()")
        elif line.strip().startswith("ch += [") or line.strip() == "ch.remove(new_char)":
            continue
        else:
            lines.append(line.replace("random.choice(ch)[0]", "next(names)"))
    module.solution_names = solution_names
    exec(compile("\n".join(lines), "<gsm_solution_names>", "exec"), module.__dict__)

    original_draw = module.drawNecessary2
    def draw_nonempty_graph(graph):
        if not graph.abstractparameters and not graph.instanceparameters:
            raise ValueError("Empty necessary graph.")
        return original_draw(graph)
    module.drawNecessary2 = draw_nonempty_graph
    return module


def generate_candidate(upstream_root, worker_id, horizon, template, candidate_index, *, namespace=None, split="test"):
    prepare_generator(upstream_root)
    budgets = next(values for (low, high), values in GENERATOR_BUDGETS.items() if low <= horizon < high)
    generation_seed = seed_for(SEED, namespace or GENERATION_NAMESPACE, worker_id, horizon, template, candidate_index)
    try:
        record = generate_upstream_record(
            upstream_root, candidate_id=candidate_index, generation_seed=generation_seed,
            split=split, template=template, op_max=budgets[candidate_index % len(budgets)],
            **GENERATION,
        )
    except (ValueError, AssertionError) as error:
        # These are expected rejections from the upstream random graph builder.
        message = str(error)
        if message == "Empty necessary graph.":
            return None, "empty_graph"
        if message == "countattempt > needed":
            return None, "edge_attempt_limit"
        if message == "Negative values are detected.":
            return None, "upstream_numeric"
        if message == "Cannot find any instance parameter that has cop < mop." or (
            message.startswith("node ") and message.endswith(" has no adjacent nodes.")
        ):
            return None, "graph_error"
        raise
    record["generation_worker_id"] = worker_id
    record["generation_target_horizon"] = horizon
    valid, reason = record_meets_constraints(record, w_min=min(HORIZONS), w_max=max(HORIZONS), **CONSTRAINTS)
    return (record, "accepted") if valid else (None, reason)
