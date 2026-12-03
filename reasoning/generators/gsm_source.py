"""GSM-Infinite source generation, canonical representation and verification."""
from __future__ import annotations

import hashlib
import importlib
import json
import random
import re
import sys
import types
from collections import Counter, deque
from contextlib import contextmanager
from pathlib import Path
from typing import Iterable, Mapping, Sequence

CANONICAL_RECORD_SCHEMA = "gsm_infinite_canonical_record_v1"

CONDITIONS = ("full", "drop")

TEMPLATES = (
    "crazy_zootopia",
    "teachers_in_school",
    "movie_festival_awards",
)

ANSWER_MARKER = "[ANSWER]"


def stable_signature(value) -> str:
    payload = json.dumps(value, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def stable_int_seed(*parts) -> int:
    payload = "\0".join(str(part) for part in parts)
    value = int.from_bytes(hashlib.sha256(payload.encode("utf-8")).digest()[:8], "big")
    return value & ((1 << 63) - 1)


def canonical_source_content(record: Mapping) -> dict:
    return {
        "template": str(record["template"]),
        "question": str(record["question"]),
        "answer": int(record["answer"]),
        "nodes": list(record["nodes"]),
        "statement_texts": [str(item["text"]) for item in record["statements"]],
    }


def canonical_core_content(record: Mapping) -> dict:
    nodes = {str(node["node_id"]): node for node in record["nodes"]}
    return {
        "answer_node_id": str(record["answer_node_id"]),
        "nodes": [nodes[str(node_id)] for node_id in record["topological_order"]],
    }


def canonical_source_id(record: Mapping) -> str:
    return stable_signature(canonical_source_content(record))


def canonical_core_id(record: Mapping) -> str:
    return stable_signature(canonical_core_content(record))


def _clean_instruction(text: str) -> str:
    """Remove the upstream answer-format sentence; this study uses [ANSWER]."""
    text = " ".join(str(text).split())
    text = re.sub(
        r"\s*Final answer needs to be presented in the format\s*"
        r"['\"]Answer:\s*xxx['\"],?\s*where xxx is the number you calculated\.?",
        "",
        text,
        flags=re.IGNORECASE,
    )
    return text.strip()


def _answer_relevant_statements(record: Mapping) -> list[Mapping]:
    statements = [
        statement
        for statement in record["statements"]
        if bool(statement.get("answer_relevant", False))
    ]
    return sorted(statements, key=lambda item: int(item["order"]))


def render_prompt(record: Mapping) -> str:
    """Render the plain prompt shared by SFT and generation evaluation."""
    instruction = _clean_instruction(record["instruction"])
    statements = []
    for item in _answer_relevant_statements(record):
        sentence = str(item["text"]).strip()
        if sentence and sentence[-1] not in ".!?":
            sentence += "."
        statements.append(sentence)
    if not statements:
        raise ValueError(f"source {record.get('source_id')} has no answer statements")
    question = str(record["question"]).strip()
    return "\n".join(
        [
            instruction,
            "",
            " ".join(statements),
            "",
            f"Question: {question}",
            "Give a concise solution. End with [ANSWER] followed by the integer.",
            "Solution:",
            "",
        ]
    )


def _node_names(record: Mapping) -> dict[str, str]:
    return {str(node["node_id"]): str(node["name"]) for node in record["nodes"]}


def _expression_text(expression: Mapping, names: Mapping[str, str], *, parent=0) -> str:
    op = expression["op"]
    precedence = {"add": 1, "sub": 1, "mul": 2, "ref": 3, "literal": 3}
    if op == "ref":
        return names[str(expression["node_id"])]
    if op == "literal":
        return str(int(expression["value"]))
    if op not in {"add", "sub", "mul"}:
        raise ValueError(f"unknown expression operation: {op!r}")
    args = list(expression["args"])
    if op == "sub" and len(args) != 2:
        raise ValueError("subtraction must have exactly two arguments")
    symbol = {"add": " + ", "sub": " - ", "mul": " * "}[op]
    value = symbol.join(
        _expression_text(arg, names, parent=precedence[op]) for arg in args
    )
    if precedence[op] < parent:
        return f"({value})"
    return value


def render_event(record: Mapping, event: Mapping) -> str:
    names = _node_names(record)
    expression = _expression_text(event["expression"], names)
    return f"{event['name']} = {expression} = {int(event['value'])}"


def render_record_view(record: Mapping, condition: str, view_slot: int) -> dict[str, str]:
    condition = str(condition)
    view_slot = int(view_slot)
    if condition not in CONDITIONS:
        raise ValueError(f"unknown GSM-Infinite condition: {condition!r}")
    if not 0 <= view_slot < 4:
        raise ValueError(f"view_slot must be in 0..3, got {view_slot}")

    events = list(record["events"])
    if condition == "drop" and view_slot > 0:
        masks = {int(item["view_slot"]): item for item in record["drop_masks"]}
        if view_slot not in masks:
            raise ValueError(
                f"source {record.get('source_id')} lacks Drop mask slot {view_slot}"
            )
        kept = set(str(value) for value in masks[view_slot]["kept_event_ids"])
        events = [event for event in events if str(event["event_id"]) in kept]

    lines = [render_event(record, event) for event in events]
    lines.append(f"{ANSWER_MARKER} {int(record['answer'])}")
    completion = "\n".join(lines)
    if completion.count(ANSWER_MARKER) != 1:
        raise AssertionError("GSM-Infinite completion must contain exactly one [ANSWER]")
    forbidden = ("<think>", "</think>", "[CALC]", "[GIVEN]", "[DERIVED]")
    if any(marker in completion for marker in forbidden):
        raise AssertionError("forbidden reasoning marker appeared in completion")
    return {"prompt": render_prompt(record), "completion": completion}


def sample_drop_mask(
    event_ids: Sequence[str],
    *,
    seed: int,
    drop_probability: float = 0.30,
    max_attempts: int = 100,
) -> dict:
    event_ids = [str(value) for value in event_ids]
    if len(event_ids) < 2:
        raise ValueError("a partial trace requires at least two derived events")
    if not 0.0 < float(drop_probability) < 1.0:
        raise ValueError("drop_probability must be strictly between zero and one")
    for attempt in range(int(max_attempts)):
        one_seed = stable_int_seed(seed, "drop_attempt", attempt)
        rng = random.Random(one_seed)
        dropped = [
            event_id for event_id in event_ids if rng.random() < drop_probability
        ]
        if 0 < len(dropped) < len(event_ids):
            dropped_set = set(dropped)
            kept = [value for value in event_ids if value not in dropped_set]
            return {
                "seed": int(one_seed),
                "attempt": int(attempt),
                "dropped_event_ids": dropped,
                "kept_event_ids": kept,
                "realized_drop_rate": len(dropped) / len(event_ids),
            }
    raise RuntimeError(f"failed to sample a proper Drop mask after {max_attempts} attempts")


def add_drop_masks(
    record: dict,
    *,
    seed: int = 42,
    drop_probability: float = 0.30,
) -> dict:
    event_ids = [str(event["event_id"]) for event in record["events"]]
    masks = []
    for view_slot in range(1, 4):
        one = sample_drop_mask(
            event_ids,
            seed=stable_int_seed(seed, record["source_id"], "drop", view_slot),
            drop_probability=drop_probability,
        )
        one["view_slot"] = view_slot
        masks.append(one)
    record["drop_masks"] = masks
    return record


def evaluate_expression(expression: Mapping, values: Mapping[str, int]) -> int:
    op = expression["op"]
    if op == "literal":
        return int(expression["value"])
    if op == "ref":
        return int(values[str(expression["node_id"])])
    args = [evaluate_expression(arg, values) for arg in expression["args"]]
    if op == "add":
        return sum(args)
    if op == "mul":
        value = 1
        for item in args:
            value *= item
        return value
    if op == "sub" and len(args) == 2:
        return args[0] - args[1]
    raise ValueError(f"invalid expression: {expression}")


def _calculated_node_ids(record: Mapping) -> list[str]:
    nodes = {str(node["node_id"]): node for node in record["nodes"]}
    return [
        str(node_id)
        for node_id in record["topological_order"]
        if (nodes[str(node_id)].get("expression") or {}).get("op") != "literal"
        and nodes[str(node_id)].get("kind") != "abstract_special"
    ]


def _serialized_depths(record: Mapping) -> dict[str, int]:
    nodes = {str(node["node_id"]): node for node in record["nodes"]}
    closure = set(str(value) for value in record["answer_closure_ids"])
    depths = {}
    for node_id in map(str, record["topological_order"]):
        parents = [
            str(parent_id)
            for parent_id in nodes[node_id]["parent_ids"]
            if str(parent_id) in closure
        ]
        missing = [parent_id for parent_id in parents if parent_id not in depths]
        if missing:
            raise ValueError(f"node {node_id} is before graph parents {missing}")
        depths[node_id] = 1 + max((depths[parent] for parent in parents), default=-1)
    return depths


def _serialized_antichain_width(
    record: Mapping, selected_node_ids: Iterable[str]
) -> int:
    """Width of selected nodes under reachability in the complete answer DAG."""
    topo = [str(value) for value in record["topological_order"]]
    closure = set(str(value) for value in record["answer_closure_ids"])
    nodes = {str(node["node_id"]): node for node in record["nodes"]}
    children = {node_id: [] for node_id in topo}
    for child_id in topo:
        for parent_id in nodes[child_id]["parent_ids"]:
            parent_id = str(parent_id)
            if parent_id in closure:
                children[parent_id].append(child_id)
    descendants = {node_id: set() for node_id in topo}
    for node_id in reversed(topo):
        for child_id in children[node_id]:
            descendants[node_id].add(child_id)
            descendants[node_id].update(descendants[child_id])

    selected = [str(value) for value in selected_node_ids]
    selected_set = set(selected)
    if len(selected) != len(selected_set) or not selected_set <= closure:
        raise ValueError("invalid selected nodes for antichain width")
    match_right = {}

    def augment(left, seen):
        for right in sorted(descendants[left] & selected_set):
            if right in seen:
                continue
            seen.add(right)
            if right not in match_right or augment(match_right[right], seen):
                match_right[right] = left
                return True
        return False

    matching = sum(bool(augment(node_id, set())) for node_id in selected)
    return len(selected) - matching


def recompute_record_metrics(record: Mapping) -> dict:
    nodes = {str(node["node_id"]): node for node in record["nodes"]}
    topo = [str(value) for value in record["topological_order"]]
    relevant_nodes = [nodes[node_id] for node_id in topo]
    calculated = _calculated_node_ids(record)
    depths = _serialized_depths(record)
    child_counts = Counter(
        str(parent_id)
        for node in relevant_nodes
        for parent_id in node["parent_ids"]
    )
    return {
        "W": int(record["upstream"]["official_W"]),
        "M": len(calculated),
        "D": max(depths.values(), default=0),
        "B": _serialized_antichain_width(record, calculated),
        "B_all_nodes": _serialized_antichain_width(record, topo),
        "max_fan_in": max(
            (len(node["parent_ids"]) for node in relevant_nodes), default=0
        ),
        "reuse_count": sum(count > 1 for count in child_counts.values()),
        "implicit_event_count": sum(
            str(node["kind"]) == "abstract" for node in relevant_nodes
        ),
        "max_abs_value": max(
            (abs(int(node["value"])) for node in relevant_nodes), default=0
        ),
        "operator_counts": _operator_counts(relevant_nodes),
    }


def verify_canonical_record(record: Mapping) -> dict:
    errors = []
    if record.get("schema_version") != CANONICAL_RECORD_SCHEMA:
        errors.append(f"wrong schema {record.get('schema_version')!r}")
    nodes = {str(node["node_id"]): node for node in record.get("nodes", [])}
    if len(nodes) != len(record.get("nodes", [])):
        errors.append("duplicate node_id")
    closure = set(str(value) for value in record.get("answer_closure_ids", []))
    topo = [str(value) for value in record.get("topological_order", [])]
    if set(topo) != closure:
        errors.append("topological_order does not equal answer closure")
    if len(topo) != len(closure):
        errors.append("duplicate node in topological_order")
    try:
        expected_source_id = canonical_source_id(record)
        if str(record.get("source_id")) != expected_source_id:
            errors.append(
                f"source_id mismatch: stored={record.get('source_id')}, "
                f"calculated={expected_source_id}"
            )
        expected_core_id = canonical_core_id(record)
        if str(record.get("core_id")) != expected_core_id:
            errors.append(
                f"core_id mismatch: stored={record.get('core_id')}, "
                f"calculated={expected_core_id}"
            )
    except (KeyError, TypeError, ValueError) as error:
        errors.append(f"ID recomputation failure: {error}")
    values: dict[str, int] = {}
    event_nodes = set()
    for node_id in topo:
        node = nodes.get(node_id)
        if node is None:
            errors.append(f"missing topological node {node_id}")
            continue
        expression = node["expression"]
        references = expression_references(expression)
        parent_ids = set(str(value) for value in node.get("parent_ids", []))
        if references != parent_ids:
            errors.append(
                f"node {node_id} expression references {sorted(references)}, "
                f"but parent_ids are {sorted(parent_ids)}"
            )
        missing = sorted(references - set(values))
        if missing:
            errors.append(f"node {node_id} is before parents {missing}")
            continue
        calculated = evaluate_expression(expression, values)
        if calculated != int(node["value"]):
            errors.append(
                f"node {node_id} value mismatch: stored={node['value']}, calculated={calculated}"
            )
        values[node_id] = calculated
    events = list(record.get("events", []))
    for event in events:
        node_id = str(event["node_id"])
        event_nodes.add(node_id)
        if node_id not in nodes:
            errors.append(f"event references missing node {node_id}")
        else:
            node = nodes[node_id]
            if int(event["value"]) != int(node["value"]):
                errors.append(f"event value mismatch for {node_id}")
            if event.get("expression") != node.get("expression"):
                errors.append(f"event expression mismatch for {node_id}")
    if len(event_nodes) != len(events):
        errors.append("duplicate event node")
    expected_event_nodes = [
        node_id
        for node_id in topo
        if node_id in nodes
        and (nodes[node_id].get("expression") or {}).get("op") != "literal"
        and nodes[node_id].get("kind") != "abstract_special"
    ]
    if [str(event["node_id"]) for event in events] != expected_event_nodes:
        errors.append("events do not equal the ordered derived answer nodes")

    expected_event_ids = {str(event["event_id"]) for event in events}
    masks = list(record.get("drop_masks", []))
    if sorted(int(mask.get("view_slot", -1)) for mask in masks) != [1, 2, 3]:
        errors.append("drop masks must contain exactly view slots 1, 2, and 3")
    for mask in masks:
        dropped = set(str(value) for value in mask.get("dropped_event_ids", []))
        kept = set(str(value) for value in mask.get("kept_event_ids", []))
        if not dropped or not kept or dropped & kept or dropped | kept != expected_event_ids:
            errors.append(f"invalid event partition for drop slot {mask.get('view_slot')}")
    answer_node = str(record.get("answer_node_id"))
    if not topo or answer_node != topo[-1]:
        errors.append("answer_node_id is not the final topological node")
    if answer_node in values and int(record["answer"]) != values[answer_node]:
        errors.append("answer does not equal answer-node value")
    try:
        recomputed_metrics = recompute_record_metrics(record)
        stored_metrics = record.get("metrics", {})
        for name, calculated in recomputed_metrics.items():
            if stored_metrics.get(name) != calculated:
                errors.append(
                    f"metric {name} mismatch: stored={stored_metrics.get(name)!r}, "
                    f"calculated={calculated!r}"
                )
    except (KeyError, TypeError, ValueError) as error:
        errors.append(f"metric recomputation failure: {error}")
    try:
        distinct_views = [("full", 0), ("drop", 1), ("drop", 2), ("drop", 3)]
        for condition, slot in distinct_views:
            view = render_record_view(record, condition, slot)
            if view["completion"].count(ANSWER_MARKER) != 1:
                errors.append(f"wrong answer-marker count for {condition}/{slot}")
    except (KeyError, TypeError, ValueError, AssertionError) as error:
        errors.append(f"render failure: {error}")
    return {"ok": not errors, "errors": errors}


def expression_references(expression: Mapping) -> set[str]:
    if expression["op"] == "ref":
        return {str(expression["node_id"])}
    output: set[str] = set()
    for child in expression.get("args", []):
        output.update(expression_references(child))
    return output


def _node_kind(node) -> str:
    name = type(node).__name__
    if name == "AbstractParameterSpecial":
        return "abstract_special"
    if name == "AbstractParameter":
        return "abstract"
    if name == "InstanceParameter":
        return "instance"
    if name == "RNG":
        return "rng"
    raise TypeError(f"unknown upstream parameter node class: {name}")


def _node_id(node) -> str:
    return f"{_node_kind(node)}:{node.name}"


def _ref(node) -> dict:
    return {"op": "ref", "node_id": _node_id(node)}


def _fold_expression(op: str, args: Sequence[dict]) -> dict:
    args = list(args)
    if not args:
        raise ValueError(f"cannot build empty {op} expression")
    if len(args) == 1:
        return args[0]
    return {"op": op, "args": args}


def _pair_matches(abstract_parent, instance_parent, target) -> bool:
    if " per " not in abstract_parent.name or " in " not in instance_parent.name:
        return False
    if " in " not in target.name:
        return False
    rate_base = abstract_parent.name.split(" per ", 1)[1]
    target_place = target.name.split(" in ", 1)[1]
    instance_place = instance_parent.name.rsplit(" in ", 1)[1]
    return rate_base == instance_parent.name and target_place == instance_place


def upstream_node_expression(node) -> dict:
    """Serialize the arithmetic already chosen by the official forward solver."""
    kind = _node_kind(node)
    parents = [parent for parent in node.edgefromlist if _node_kind(parent) != "rng"]
    has_rng = any(_node_kind(parent) == "rng" for parent in node.edgefromlist)

    if kind == "abstract_special":
        if len(parents) != 1:
            raise ValueError(f"special abstract node {node.name!r} is not an alias")
        return _ref(parents[0])

    if kind == "instance":
        if not parents:
            if node.value is None:
                raise ValueError(f"instance leaf {node.name!r} has no literal value")
            return {"op": "literal", "value": int(node.value)}
        if len(parents) == 1:
            expression = _ref(parents[0])
        elif len(parents) == 2 and node.notation == "-":
            expression = {"op": "sub", "args": [_ref(parent) for parent in parents]}
        else:
            expression = _fold_expression("add", [_ref(parent) for parent in parents])
        if has_rng:
            constant = {"op": "literal", "value": int(node.rngv)}
            if node.rngnot == "+":
                expression = {"op": "add", "args": [constant, expression]}
            elif node.rngnot == "*":
                expression = {"op": "mul", "args": [constant, expression]}
            else:
                raise ValueError(f"instance {node.name!r} has an unknown RNG operation")
        return expression

    if kind != "abstract":
        raise ValueError(f"cannot serialize arithmetic for {kind}")

    abstract_parents = [p for p in parents if _node_kind(p).startswith("abstract")]
    instance_parents = [p for p in parents if _node_kind(p) == "instance"]
    used_instances = set()
    terms = []
    for abstract in abstract_parents:
        matches = [
            instance
            for instance in instance_parents
            if _pair_matches(abstract, instance, node)
        ]
        if len(matches) != 1:
            raise ValueError(
                f"abstract node {node.name!r} has {len(matches)} count matches for "
                f"rate {abstract.name!r}"
            )
        instance = matches[0]
        used_instances.add(id(instance))
        terms.append({"op": "mul", "args": [_ref(instance), _ref(abstract)]})
    terms.extend(_ref(p) for p in instance_parents if id(p) not in used_instances)
    if not terms:
        raise ValueError(f"abstract node {node.name!r} has no arithmetic terms")
    return _fold_expression("add", terms)


def _collect_nodes(initial_nodes: Iterable) -> list:
    queue = deque(initial_nodes)
    output = []
    seen_objects = set()
    ids = {}
    while queue:
        node = queue.popleft()
        if id(node) in seen_objects or _node_kind(node) == "rng":
            continue
        seen_objects.add(id(node))
        node_id = _node_id(node)
        if node_id in ids and ids[node_id] is not node:
            raise ValueError(f"upstream graph contains duplicate semantic node {node_id!r}")
        ids[node_id] = node
        output.append(node)
        queue.extend(node.edgefromlist)
        queue.extend(node.edgetolist)
    return output


def _answer_closure(answer_node) -> set:
    output = set()
    queue = [answer_node]
    while queue:
        node = queue.pop()
        if _node_kind(node) == "rng" or node in output:
            continue
        output.add(node)
        queue.extend(node.edgefromlist)
    return output


def _topological_closure(official_topo: Sequence, closure: set) -> list:
    output = [node for node in official_topo if node in closure]
    missing = closure - set(output)
    while missing:
        ready = sorted(
            [
                node
                for node in missing
                if all(
                    _node_kind(parent) == "rng"
                    or parent not in closure
                    or parent in output
                    for parent in node.edgefromlist
                )
            ],
            key=_node_id,
        )
        if not ready:
            raise ValueError("answer graph is cyclic or official topo is incomplete")
        output.extend(ready)
        missing.difference_update(ready)
    return output

class _TaggedSentence(str):
    def __new__(cls, value, node):
        output = super().__new__(cls, value)
        output.node = node
        return output

@contextmanager
def capture_upstream_statements(module):
    """Capture node/sentence identity without adding any random draws."""
    original_problem = module.problem_in_text
    original_aggregate = module.simple_aggregate
    capture: dict = {}

    def problem_in_text(G_necessary, number_range=23):
        sentences = original_problem(G_necessary, number_range=number_range)
        if len(sentences) != len(G_necessary.instanceparameters):
            raise ValueError("upstream statement/node count mismatch")
        tagged = [
            _TaggedSentence(sentence, node)
            for node, sentence in zip(G_necessary.instanceparameters, sentences)
        ]
        capture["tagged"] = tagged
        return tagged

    def simple_aggregate(problem_segments):
        text = original_aggregate(problem_segments)
        capture["ordered"] = list(problem_segments)
        return text

    module.problem_in_text = problem_in_text
    module.simple_aggregate = simple_aggregate
    try:
        yield capture
    finally:
        module.problem_in_text = original_problem
        module.simple_aggregate = original_aggregate


def locate_upstream_realistic_dir(root: str | Path) -> Path:
    root = Path(root).expanduser().resolve()
    candidates = (
        root,
        root / "data" / "realistic",
        root / "gsm-infinite" / "data" / "realistic",
    )
    for candidate in candidates:
        if (candidate / "forward_generator.py").is_file():
            return candidate
    raise FileNotFoundError(
        f"cannot find data/realistic/forward_generator.py below {root}"
    )


def load_upstream_forward_generator(root: str | Path):
    realistic = locate_upstream_realistic_dir(root)
    # The forward path imports visualization/color packages unconditionally even
    # though drawAll(verbose=False) never uses them.  Keep CPU generation usable
    # in the repository's lean training environment without copying upstream.
    try:
        import pydot  # noqa: F401
    except ImportError:
        class _UnavailableGraphvizObject:
            def __init__(self, *_args, **_kwargs):
                raise RuntimeError("pydot is required only for upstream graph drawing")

        pydot_module = types.ModuleType("pydot")
        pydot_module.Dot = _UnavailableGraphvizObject
        pydot_module.Node = _UnavailableGraphvizObject
        pydot_module.Edge = _UnavailableGraphvizObject
        sys.modules["pydot"] = pydot_module
    try:
        import termcolor  # noqa: F401
    except ImportError:
        termcolor_module = types.ModuleType("termcolor")
        termcolor_module.colored = lambda value, *_args, **_kwargs: value
        sys.modules["termcolor"] = termcolor_module

    path_string = str(realistic)
    if path_string not in sys.path:
        sys.path.insert(0, path_string)
    module = importlib.import_module("forward_generator")
    loaded = Path(module.__file__).resolve()
    expected = (realistic / "forward_generator.py").resolve()
    if loaded != expected:
        raise ImportError(
            f"forward_generator already resolves to {loaded}, expected {expected}; "
            "run each upstream checkout in a fresh process"
        )
    # Upstream stores structure nodes in sets while Node otherwise inherits the
    # identity-based object hash.  The same random seed can therefore traverse
    # those sets differently across allocations or worker processes.  Node.id
    # is unique within each generated structure, so this small execution adapter
    # makes official drawAll deterministic without changing its graph logic.
    module.Node.__hash__ = lambda node: int(node.id)
    return module


def _template_instruction(module, template: str) -> str:
    return {
        "crazy_zootopia": module.message,
        "teachers_in_school": module.messagetwo,
        "movie_festival_awards": module.messagethree,
    }[template]


def _operator_counts(nodes: Iterable[Mapping]) -> dict:
    counter = Counter()

    def visit(expression):
        counter[str(expression["op"])] += 1
        for child in expression.get("args", []):
            visit(child)

    for node in nodes:
        visit(node["expression"])
    return dict(sorted(counter.items()))


def canonical_record_from_upstream(
    *,
    module,
    output,
    capture: Mapping,
    split: str,
    candidate_id: int,
    generation_seed: int,
    template: str,
    upstream_arguments: Mapping,
    drop_seed: int = 42,
    drop_probability: float = 0.30,
) -> dict:
    (
        _problem_text,
        question,
        _official_solution,
        official_w,
        _official_id,
        abstract_nodes,
        instance_nodes,
        official_topo,
    ) = output
    if not official_topo:
        raise ValueError("upstream returned an empty answer topology")
    closure = _answer_closure(official_topo[-1])
    topo = _topological_closure(official_topo, closure)
    all_nodes = _collect_nodes(list(abstract_nodes) + list(instance_nodes) + list(topo))

    serialized_nodes = []
    for node in sorted(all_nodes, key=_node_id):
        answer_relevant = node in closure
        serialized_nodes.append(
            {
                "node_id": _node_id(node),
                "name": str(node.name),
                "kind": _node_kind(node),
                "parent_ids": [
                    _node_id(parent)
                    for parent in node.edgefromlist
                    if _node_kind(parent) != "rng"
                ],
                "value": None if node.value is None else int(node.value),
                "expression": (
                    upstream_node_expression(node) if answer_relevant else None
                ),
                "source_operation": {
                    "notation": getattr(node, "notation", None),
                    "rng_operator": getattr(node, "rngnot", None),
                    "rng_constant": getattr(node, "rngv", None),
                },
                "answer_relevant": answer_relevant,
            }
        )
    serialized_by_id = {item["node_id"]: item for item in serialized_nodes}

    ordered_sentences = capture.get("ordered")
    if ordered_sentences is None:
        raise ValueError("upstream statement order was not captured")
    statements = []
    for order, sentence in enumerate(ordered_sentences):
        node = getattr(sentence, "node", None)
        if node is None:
            raise ValueError("upstream sentence lost its source-node tag")
        statements.append(
            {
                "node_id": _node_id(node),
                "text": str(sentence),
                "order": int(order),
                "answer_relevant": node in closure,
            }
        )

    events = []
    for node in topo:
        node_id = _node_id(node)
        serialized = serialized_by_id[node_id]
        if serialized["expression"]["op"] == "literal":
            continue
        if serialized["kind"] == "abstract_special":
            continue
        events.append(
            {
                "event_id": f"event-{len(events):03d}",
                "node_id": node_id,
                "name": serialized["name"],
                "expression": serialized["expression"],
                "value": serialized["value"],
            }
        )

    upstream = dict(upstream_arguments)
    upstream["official_W"] = int(official_w)
    record = {
        "schema_version": CANONICAL_RECORD_SCHEMA,
        "source_id": "",
        "core_id": "",
        "split": str(split),
        "candidate_id": int(candidate_id),
        "generation_seed": int(generation_seed),
        "template": str(template),
        "upstream": upstream,
        "instruction": _template_instruction(module, template),
        "question": str(question),
        "answer": int(official_topo[-1].value),
        "metrics": {},
        "nodes": serialized_nodes,
        "topological_order": [_node_id(node) for node in topo],
        "answer_node_id": _node_id(official_topo[-1]),
        "answer_closure_ids": [_node_id(node) for node in topo],
        "statements": statements,
        "events": events,
        "drop_masks": [],
    }
    record["metrics"] = recompute_record_metrics(record)
    record["source_id"] = canonical_source_id(record)
    record["core_id"] = canonical_core_id(record)
    add_drop_masks(record, seed=drop_seed, drop_probability=drop_probability)
    verification = verify_canonical_record(record)
    if not verification["ok"]:
        raise ValueError(
            f"canonical source {record['source_id']} failed verification: "
            f"{verification['errors']}"
        )
    return record


def generate_upstream_record(
    upstream_root: str | Path,
    *,
    candidate_id: int,
    generation_seed: int,
    split: str,
    op_max: int,
    template: str,
    ip_max: int = 20,
    number_range: int = 5,
    d: int = 2,
    drop_seed: int = 42,
    drop_probability: float = 0.30,
) -> dict:
    """Call official ``drawAll`` once and convert its mutable graph to JSON."""
    if template not in TEMPLATES:
        raise ValueError(f"unknown template: {template!r}")
    module = load_upstream_forward_generator(upstream_root)
    random.seed(int(generation_seed))
    module.np.random.seed(int(generation_seed) % (2**32))
    draw_arguments = {
        "op_max": int(op_max),
        "ip_max": int(ip_max),
        "force": True,
        "mod": -1,
        "number_range": int(number_range),
        "strictline": -1,
        "outputlistparameters": True,
        "target_length": "zero_context",
        "template": str(template),
        "d": int(d),
        "oplist": None,
    }
    with capture_upstream_statements(module) as capture:
        output = module.drawAll(
            verbose=False,
            tokenizer=None,
            **draw_arguments,
        )
    provenance = dict(draw_arguments)
    provenance["deterministic_structure_node_hash"] = "Node.id"
    return canonical_record_from_upstream(
        module=module,
        output=output,
        capture=capture,
        split=split,
        candidate_id=candidate_id,
        generation_seed=generation_seed,
        template=template,
        upstream_arguments=provenance,
        drop_seed=drop_seed,
        drop_probability=drop_probability,
    )


def record_meets_constraints(
    record: Mapping,
    *,
    w_min: int,
    w_max: int,
    min_m: int = 8,
    min_d: int = 6,
    min_implicit_events: int = 1,
    max_abs_value: int = 999,
) -> tuple[bool, str]:
    metrics = record["metrics"]
    checks = (
        (int(w_min) <= int(metrics["W"]) <= int(w_max), "W"),
        (int(metrics["M"]) >= int(min_m), "M"),
        (int(metrics["D"]) >= int(min_d), "D"),
        (
            int(metrics["implicit_event_count"]) >= int(min_implicit_events),
            "implicit_event_count",
        ),
        (int(metrics["max_abs_value"]) <= int(max_abs_value), "max_abs_value"),
        (
            all(
                1 <= int(node["value"]) <= int(max_abs_value)
                for node in record["nodes"]
                if bool(node["answer_relevant"])
            ),
            "core_value_range",
        ),
    )
    for passed, name in checks:
        if not passed:
            return False, name
    return True, "accepted"
