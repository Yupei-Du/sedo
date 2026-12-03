"""Score integer answers and the generated step of the GSM prefix task."""
import ast
from collections import defaultdict
import re


def parse_expression(text, nodes):
    """Parse only this task's names, integers, +, -, *. Never eval model text."""
    names = {n["name"]: f"v{i}" for i, n in enumerate(nodes)}
    ids = {names[n["name"]]: n["node_id"] for n in nodes}
    pattern = "|".join(re.escape(n) for n in sorted(names, key=len, reverse=True))
    text = re.sub(pattern, lambda m: names[m.group()], text)

    def visit(node):
        if isinstance(node, ast.Constant) and type(node.value) is int:
            return {"op": "literal", "value": node.value}
        if isinstance(node, ast.Name) and node.id in ids:
            return {"op": "ref", "node_id": ids[node.id]}
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
            child = visit(node.operand)
            if child["op"] == "literal":
                return {"op": "literal", "value": -child["value"]}
        if isinstance(node, ast.BinOp) and type(node.op) in (ast.Add, ast.Sub, ast.Mult):
            return {"op": {ast.Add: "add", ast.Sub: "sub", ast.Mult: "mul"}[type(node.op)],
                    "args": [visit(node.left), visit(node.right)]}
        raise ValueError("Expression is outside the task's arithmetic grammar")

    return visit(ast.parse(text.strip(), mode="eval").body)


def evaluate(expr, values):
    op = expr["op"]
    if op == "literal":
        return int(expr["value"])
    if op == "ref":
        return values.get(expr["node_id"])
    args = [evaluate(a, values) for a in expr["args"]]
    if None in args:
        return None
    if op == "add":
        return sum(args)
    if op == "sub":
        return args[0] - args[1]
    value = 1
    for a in args:
        value *= a
    return value


def expression_matches(actual, expected, record, available):
    """Recognize aliases, commutativity, and substitution of available operands.

    Preserve numeric operands: 2+40 must not match 13+29 just because both are 42.
    Unrecognized algebraic rewrites are sent to review, not called math errors.
    """
    aliases = {n["node_id"]: n["expression"]["node_id"] for n in record["nodes"]
               if n.get("expression") and n["expression"]["op"] == "ref"}

    def root(node_id):
        for _ in range(len(aliases) + 1):
            if node_id not in aliases:
                return node_id
            node_id = aliases[node_id]
        raise ValueError("Cyclic canonical alias")

    def tree(expr):
        op = expr["op"]
        if op == "ref":
            return (op, root(expr["node_id"]))
        if op == "literal":
            return (op, int(expr["value"]))
        children = []
        for arg in expr["args"]:
            child = tree(arg)
            children.extend(child[1:] if op in ("add", "mul") and child[0] == op else [child])
        return (op, *children)

    bindings = defaultdict(set)
    for node_id, value in available.items():
        bindings[root(node_id)].add(value)

    def match(a, b):
        if a == b:
            return True
        if b[0] == "ref" and a[0] == "literal":
            return a[1] in bindings[b[1]]
        if a[0] != b[0] or len(a) != len(b) or a[0] in ("ref", "literal"):
            return False
        if a[0] == "sub":
            return all(match(x, y) for x, y in zip(a[1:], b[1:]))

        def assign(left, right):
            if not left:
                return True
            return any(match(left[0], item) and assign(left[1:], right[:i] + right[i+1:])
                       for i, item in enumerate(right))

        return assign(a[1:], b[1:])

    return match(tree(actual), tree(expected))


def parse_step_expression(text, nodes):
    text = text.strip().replace('×', '*')
    names_pattern = '|'.join(re.escape(n['name']) for n in sorted(nodes, key=lambda n: len(n['name']), reverse=True))
    text = re.sub(r'\b(?:the )?number of (' + names_pattern + r')', r'\1', text)
    # Only recognize the exact relation phrases used by the question templates.
    relation = re.fullmatch(r'([+-]?\d+) (more than|fewer than|less than|times) (.+)', text)
    if relation:
        number, op, name = relation.groups()
        names = {n['name'] for n in nodes}
        for prefix in ['', 'the number of ', 'number of ', 'the ']:
            if name.startswith(prefix) and name[len(prefix):] in names:
                name = name[len(prefix):]
                break
        if name not in names:
            raise ValueError('Unknown name in relation')
        symbol = {'more than': '+', 'fewer than': '-', 'less than': '-', 'times': '*'}[op]
        text = f'({name}) {symbol} {number}'
    return parse_expression(text, nodes)


def rescore(record, case, row):
    event = record['events'][case['event_index']]
    available = {n['node_id']: n['value'] for n in record['nodes']
                 if (n.get('expression') or {}).get('op') == 'literal'}
    available.update({e['node_id']: e['value'] for e in record['events'][:case['event_index']]})
    # An alias of a known value is known even if its own event comes later.
    for _ in record['nodes']:
        added = False
        for node in record['nodes']:
            expr = node.get('expression') or {}
            if expr.get('op') == 'ref' and node['node_id'] not in available and expr['node_id'] in available:
                available[node['node_id']] = available[expr['node_id']]
                added = True
        if not added:
            break
    parts = [x.strip() for x in row['text'].split('=')]
    result = int(parts[-1]) if re.fullmatch(r'[+-]?\d+', parts[-1]) else None
    out = dict(correct=False, value_correct=result == event['value'], category=None, needs_review=False)
    if row['stop_reason'] == 'length':
        out['category'] = 'truncated'
    elif len(parts) == 1 and result is not None:
        out['category'] = 'answer_only_correct' if out['value_correct'] else 'wrong_value'
    elif result is not None and not out['value_correct']:
        out['category'] = 'wrong_value'
    else:
        try:
            if result is None:
                raise ValueError('No final integer')
            expressions = [parse_step_expression(x, record['nodes']) for x in parts[:-1]]
            values = [evaluate(e, available) for e in expressions]
            if any(v is None for v in values):
                raise ValueError('Unknown or unavailable operand')
            if any(v != result for v in values):
                out['category'] = 'inconsistent_equation'
            elif not expression_matches(expressions[0], event['expression'], record, available):
                out.update(category='unverified_expression', needs_review=True)
            else:
                out.update(correct=True, category='ok')
        except (ValueError, SyntaxError, TypeError, RecursionError) as exc:
            out.update(category='unparsed', needs_review=True, detail=str(exc))
    return out


def result_metrics(case, row):
    last = row['text'].rsplit('=', 1)[-1].strip()
    answer = int(last) if re.fullmatch(r'[+-]?\d+', last) else None
    truncated = row['stop_reason'] == 'length'
    return dict(answer=answer, parseable=answer is not None, truncated=truncated,
                correct=answer == case['gold'] and not truncated)


def integer_metrics(case, row):
    text = row['text']
    valid = re.fullmatch(r'\s*[+-]?\d+\s*', text) is not None
    truncated = row['stop_reason'] == 'length'
    correct = valid and int(text) == case['gold'] and not truncated
    category = 'truncated' if truncated else 'ok' if correct else 'wrong_value' if valid else 'format_error'
    return dict(correct=correct, format_valid=valid, category=category)
