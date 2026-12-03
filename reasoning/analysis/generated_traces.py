"""Classify the first incorrect value in greedy GSM-Infinite solutions."""
import argparse
import ast
from math import prod
import re
from pathlib import Path

import pandas as pd

from reasoning.analysis.utils import BINS, summarize
from reasoning.store import records


def canonical(operation, children):
    # A + B and B + A count as the same formula; so do nested sums.
    if operation in ("add", "mul"):
        children = [part for child in children
                    for part in (child[1:] if child[0] == operation else [child])]
        children = sorted(children, key=repr)
    return (operation, *children)


def expression_references(expression):
    if expression[0] == "ref":
        return {expression[1]}
    if expression[0] == "literal":
        return set()
    return set().union(*(expression_references(child) for child in expression[1:]))


def expression_value(expression, values):
    operation, *children = expression
    if operation == "ref":
        return values[children[0]]
    if operation == "literal":
        return children[0]
    numbers = [expression_value(child, values) for child in children]
    if operation == "add":
        return sum(numbers)
    if operation == "mul":
        return prod(numbers)
    return numbers[0] - numbers[1]


def parsed_expression(formula, pattern, aliases, original_names):
    formula = pattern.sub(lambda match: aliases[match.group()], formula)
    # Unknown variable text is a parse outcome, not a guessed variable.
    if not re.fullmatch(r"[v0-9\s()+*\-]+", formula):
        return None

    def convert(node):
        if isinstance(node, ast.Constant):
            return ("literal", node.value)
        if isinstance(node, ast.Name):
            return ("ref", original_names[node.id]) if node.id in original_names else None
        if isinstance(node, ast.UnaryOp):
            child = convert(node.operand)
            return ("literal", -child[1]) if child is not None and child[0] == "literal" and isinstance(node.op, ast.USub) else None
        if not isinstance(node, ast.BinOp):
            return None
        operation = {ast.Add: "add", ast.Sub: "sub", ast.Mult: "mul"}.get(type(node.op))
        children = [convert(node.left), convert(node.right)]
        return canonical(operation, children) if operation and None not in children else None

    try:
        node = ast.parse(formula.strip(), mode="eval").body
    except SyntaxError:
        return None
    return convert(node)


def analyze_trace(text, variables):
    aliases = {name: f"v{index}" for index, name in enumerate(variables)}
    original_names = {alias: name for name, alias in aliases.items()}
    pattern = re.compile(r"(?<!\w)(?:" + "|".join(re.escape(name) for name in sorted(variables, key=len, reverse=True)) + r")(?!\w)")
    visible_values = {name: variable["value"] for name, variable in variables.items() if variable["given"]}
    prior_issue = False
    results = []
    for line_number, line in enumerate(text.splitlines(), 1):
        line = line.strip()
        if line.startswith("[ANSWER]"):
            break
        if not line:
            continue
        result = dict(line_number=line_number, line=line, state="line_parse_error", correct=None,
                      consistent=None, prior_issue=prior_issue)
        parts = [part.strip() for part in line.split("=")]
        if len(parts) == 3 and re.fullmatch(r"[+-]?\d+", parts[-1]):
            name, formula, value_text = parts
            value = int(value_text)
            result["state"] = "unknown_variable"
            if name in variables:
                teacher = variables[name]
                result["correct"] = value == teacher["value"]
                expression = parsed_expression(formula, pattern, aliases, original_names)
                missing = teacher["dependencies"] - visible_values.keys()
                wrong = {dependency for dependency in teacher["dependencies"] & visible_values.keys()
                         if visible_values[dependency] != variables[dependency]["value"]}
                if expression is None:
                    result["state"] = "expression_parse_error"
                elif expression != teacher["expression"]:
                    result["state"] = "expression_mismatch"
                else:
                    if missing and wrong:
                        result["state"] = "missing_and_wrong"
                    elif missing:
                        result["state"] = "missing_only"
                    elif wrong:
                        result["state"] = "wrong_only"
                    else:
                        result["state"] = "available_correct"
                if expression is not None and expression_references(expression) <= visible_values.keys():
                    result["consistent"] = value == expression_value(expression, visible_values)
            visible_values[name] = value
        formula_problem = result["state"] in ("line_parse_error", "unknown_variable", "expression_parse_error", "expression_mismatch")
        prior_issue = prior_issue or formula_problem or result["correct"] is False
        results.append(result)
    return results


def gsm_variables(question):
    nodes = [node for node in question["problem"]["nodes"]
             if node.get("answer_relevant", True) and node.get("expression")]
    aliases = {node["name"]: f"v{index}" for index, node in enumerate(nodes)}
    original_names = {alias: name for name, alias in aliases.items()}
    pattern = re.compile(r"(?<!\w)(?:" + "|".join(re.escape(name) for name in sorted(aliases, key=len, reverse=True)) + r")(?!\w)")
    teacher_formulas = {step["name"]: step["text"].split("=")[1].strip() for step in question["steps"]}
    variables = {}
    for node in nodes:
        name = node["name"]
        given = node["expression"]["op"] == "literal"
        # Compare rendered formulas with rendered formulas, using the same grammar.
        expression = (("literal", int(node["value"])) if given else
                      parsed_expression(teacher_formulas[name], pattern, aliases, original_names))
        variables[name] = dict(value=int(node["value"]), expression=expression, given=given,
                               dependencies=expression_references(expression))
    return variables


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("questions", type=Path)
    parser.add_argument("greedy", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    low, _, high, _ = BINS["gsm"]
    predictions = {row["id"]: row["greedy"] for row in records(args.greedy)}
    rows = []
    for question in records(args.questions):
        if low <= question["horizon"] < high:
            trace = analyze_trace(predictions[question["id"]]["text"], gsm_variables(question))
            first = next((step["state"] for step in trace if step["correct"] is False), "none")
            rows.append(dict(id=question["id"], horizon=question["horizon"], first_wrong=first))
    table = summarize(pd.DataFrame(rows), "gsm", ["first_wrong"], questions=("id", "size"))
    args.output.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.output / "first_wrong.csv", index=False)


if __name__ == "__main__":
    main()
