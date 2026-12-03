"""Published GSM records carry the native graph and rendered teacher steps."""

import re


def render_prompt(record):
    """Keep answer-relevant statements and use the release answer format."""
    instruction = " ".join(str(record["instruction"]).split())
    instruction = re.sub(
        r"\s*Final answer needs to be presented in the format\s*"
        r"['\"]Answer:\s*xxx['\"],?\s*where xxx is the number you calculated\.?",
        "",
        instruction,
        flags=re.IGNORECASE,
    ).strip()
    relevant_statements = sorted(
        (
            statement
            for statement in record["statements"]
            if statement.get("answer_relevant", False)
        ),
        key=lambda statement: int(statement["order"]),
    )
    sentences = []
    for statement in relevant_statements:
        sentence = str(statement["text"]).strip()
        if sentence and sentence[-1] not in ".!?":
            sentence += "."
        sentences.append(sentence)
    if not sentences:
        raise ValueError(f"source {record.get('source_id')} has no answer statements")
    question = str(record["question"]).strip()
    return "\n".join(
        [
            instruction,
            "",
            " ".join(sentences),
            "",
            f"Question: {question}",
            "Give a concise solution. End with [ANSWER] followed by the integer.",
            "Solution:",
            "",
        ]
    )


def convert(row):
    return dict(
        id=row["source_id"],
        problem={
            "prompt": render_prompt(row),
            "question": row["question"],
            "nodes": row["nodes"],
            "statements": row["statements"],
            "core_id": row["core_id"],
            "template": row["template"],
            "instruction": row["instruction"],
        },
        steps=[dict(event, text=render_event(row, event)) for event in row["events"]],
        answer=int(row["answer"]),
        horizon=int(row["metrics"]["W"]),
        provenance={"generation_seed": row.get("generation_seed")},
    )


def expression_text(expression, names, parent=0):
    op = expression["op"]
    if op == "ref":
        return names[str(expression["node_id"])]
    if op == "literal":
        return str(int(expression["value"]))
    precedence = {"add": 1, "sub": 1, "mul": 2}[op]
    args = expression["args"]
    symbol = {"add": " + ", "sub": " - ", "mul": " * "}[op]
    # Right operands of subtraction must keep equal-precedence parentheses.
    parts = [
        expression_text(arg, names, precedence + int(op == "sub" and i > 0))
        for i, arg in enumerate(args)
    ]
    result = symbol.join(parts)
    return f"({result})" if precedence < parent else result


def render_event(row, event):
    names = {str(node["node_id"]): node["name"] for node in row["nodes"]}
    expression = expression_text(event["expression"], names)
    return f"{event['name']} = {expression} = {int(event['value'])}"


def render(row):
    return (
        row["problem"]["prompt"],
        [step["text"] for step in row["steps"]],
        f"[ANSWER] {row['answer']}",
    )


def score(row, text):
    if text.count("[ANSWER]") != 1:
        return dict(correct=False, parsed=False)
    suffix = text.split("[ANSWER]")[1].strip()
    if not re.fullmatch(r"[+-]?(?:\d+|\d{1,3}(?:,\d{3})+)", suffix):
        return dict(correct=False, parsed=False)
    try:
        value = int(suffix.replace(",", ""))
    except ValueError:
        return dict(correct=False, parsed=False)
    return dict(correct=value == row["answer"], parsed=True)


def identity(row):
    return row["problem"]["core_id"]
