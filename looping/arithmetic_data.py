"""Direct arithmetic, paired shots, and deduplicated constituent-operation controls."""
import argparse
import ast
from pathlib import Path
import random

from looping.data_io import write_json, write_jsonl
from reasoning.generators.gsm_source import stable_int_seed

SHOTS = [0, 1, 3]
DEMOS = {
    'add_sub': [('((7 + 4) - 2) + 3', 12), ('((8 - 3) + 6) - 2', 9), ('((4 + 5) - 3) + 7', 13)],
    'mixed': [('((3 + 4) * 2) - 5', 9), ('((8 - 3) * 4) + 2', 22), ('((6 * 3) - 4) + 7', 21)],
}


def calculate(text):
    """Independent evaluation of our integer-only arithmetic syntax."""
    def walk(n):
        if isinstance(n, ast.Constant) and type(n.value) is int:
            return n.value
        assert isinstance(n, ast.BinOp)
        left, right = walk(n.left), walk(n.right)
        if isinstance(n.op, ast.Add): return left + right
        if isinstance(n.op, ast.Sub): return left - right
        assert isinstance(n.op, ast.Mult)
        return left * right
    return walk(ast.parse(text, mode='eval').body)


def make_problem(depth, group, rng):
    value = rng.randint(1, 49)
    expression = str(value)
    visited = {value}
    operations = []
    for step in range(depth):
        choices = []
        for op in ('+', '-') if group == 'add_sub' else ('+', '-', '*'):
            for operand in range(2 if op == '*' else 1, 10):
                result = value + operand if op == '+' else value - operand if op == '-' else value * operand
                if 0 <= result <= 99 and result not in visited:
                    choices.append((op, operand, result))
        if not choices: return None
        op, operand, result = rng.choice(choices)
        operations.append(dict(expression=f'{value} {op} {operand}', answer=result, op=op))
        expression = f'{expression if step == 0 else "(" + expression + ")"} {op} {operand}'
        value = result
        visited.add(value)
    if group == 'mixed' and not any(x['op'] == '*' for x in operations): return None
    assert calculate(expression) == value
    return dict(depth=depth, group=group, expression=expression, answer=value, operations=operations)


def prompt(expression, group, shots):
    prefix = 'Give only the integer answer. Do not show your work.\n\n'
    for example, answer in DEMOS[group][:shots]:
        prefix += f'{example} = {answer}\n'
    if shots: prefix += '\n'
    return prefix + expression + ' = '


def build(per_group=150, data_seed=20260923):
    records = []
    controls = {}
    reserved = {expr for examples in DEMOS.values() for expr, _ in examples}
    seen = set(reserved)
    for group in DEMOS:
        for depth in range(1, 9):
            rng = random.Random(stable_int_seed(data_seed, group, str(depth)))
            accepted = 0
            for _ in range(100000):
                if accepted == per_group: break
                r = make_problem(depth, group, rng)
                if r is None or r['expression'] in seen: continue
                seen.add(r['expression'])
                r.update(source_id=f'arithmetic-{group}-d{depth}-{accepted}', family='arithmetic')
                r['control_ids'] = []
                for operation in r['operations']:
                    key = (group, operation['expression'])
                    if key not in controls:
                        controls[key] = dict(source_id=f'control-{group}-{len(controls)}', family='constituent',
                                             depth=1, group=group, expression=operation['expression'], answer=operation['answer'])
                    r['control_ids'].append(controls[key]['source_id'])
                records.append(r)
                accepted += 1
            assert accepted == per_group, (group, depth, accepted)
    records += list(controls.values())
    cases = []
    for r in records:
        for shots in SHOTS:
            cases.append(dict(case_id=f"{r['source_id']}:shot{shots}", source_id=r['source_id'],
                              family=r['family'], condition='answer', depth=r['depth'], group=r['group'], shots=shots,
                              prompt=prompt(r['expression'], r['group'], shots), gold=r['answer'],
                              gold_completion=str(r['answer']), budget=16))
    assert len({c['case_id'] for c in cases}) == len(cases)
    return records, cases


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    a.output.mkdir(parents=True, exist_ok=True)
    records, cases = build()
    write_jsonl(a.output / 'records.jsonl', records)
    write_jsonl(a.output / 'cases.jsonl', cases)
    write_json(a.output / 'demos.json', DEMOS)
    print(f"Wrote {len(cases)} prompts to {a.output}")


if __name__ == '__main__': main()
