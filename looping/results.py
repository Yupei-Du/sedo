"""Rebuild the paper's looped-LM figures from the saved per-question scores."""
import argparse
import csv
import json
from pathlib import Path
from statistics import mean

from looping.arithmetic_data import build
from looping.data_io import read_jsonl
from looping.scoring import result_metrics, integer_metrics


def paper_cases(source_root):
    groups = {}
    for suite, directory in [('answer', 'direct_arithmetic_v1'), ('gold', 'scale_test_v1')]:
        selected = {}
        path = source_root / directory / 'cases.jsonl'
        if suite == 'answer' and not path.exists():
            _, cases = build()
        else:
            cases = read_jsonl(path)
        for c in cases:
            if suite == 'answer' and c['family'] == 'arithmetic' and c['shots'] == 3 and c['depth'] <= 4:
                selected[c['case_id']] = (f"answer_only_{c['depth']}op_pct", c['gold'])
            if suite == 'gold' and c['family'] == 'gsm' and 2 <= c['depth'] <= 4:
                selected[c['case_id']] = (c['condition'], c['gold'])
        groups[suite] = selected
    return groups


def score_file(path, groups):
    by_group = {}
    seen = set()
    with path.open() as f:
        for line in f:
            row = json.loads(line)
            case_id = row['case_id']
            if case_id not in groups:
                continue
            assert case_id not in seen, (path, case_id)
            seen.add(case_id)
            group, gold = groups[case_id]
            score = result_metrics if group == 'step' else integer_metrics
            by_group.setdefault(group, []).append(score({'gold': gold}, row)['correct'])
    assert seen == groups.keys(), (path, len(seen), len(groups))
    return {group: (sum(scores), len(scores)) for group, scores in by_group.items()}


def write_table(output, name, rows, columns):
    with (output / f'looping_{name}.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=columns, extrasaction='ignore', lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source-root', type=Path, required=True, help='Parent of the two frozen prompt suites')
    p.add_argument('--retro-results', type=Path, required=True)
    p.add_argument('--ouro-results', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    groups = paper_cases(a.source_root)
    a.output.mkdir(parents=True, exist_ok=True)
    ops = [f'answer_only_{i}op_pct' for i in range(1, 5)]
    step, value = 'step_numeric_gold_prefix_pct', 'value_gold_prefix_pct'
    cross_model, numeric_control = [], []

    for key, model in [('tinyllama', 'TinyLlama'), ('olmo', 'OLMo'), ('14b', 'Ouro-1.4B'), ('26b', 'Ouro-2.6B')]:
        recurrent = key in ('tinyllama', 'olmo')
        seeds = [42, 43, 44] if recurrent else [42]
        rows = []
        for loops in ([1, 2, 4, 8] if recurrent else [1, 2, 3, 4]):
            counts = []
            for seed in seeds:
                cell = {}
                for suite, cases in groups.items():
                    directory = (a.retro_results / key / suite / f'seed{seed}' if recurrent
                                 else a.ouro_results / key / suite)
                    cell.update(score_file(directory / f'r{loops}' / 'predictions.jsonl', cases))
                counts.append(cell)
            pct = {group: mean(100 * c[group][0] / c[group][1] for c in counts) for group in counts[0]}
            row = dict(loops=loops, **{op: pct[op] for op in ops}, **{step: pct['step'], value: pct['value']})
            rows.append(row)
            cross_model.append(dict(model=model, **row, answer_only_mean_2to4_pct=mean(pct[op] for op in ops[1:]),
                                    arithmetic_pct=pct['value']))
            correct = [c['numeric'][0] for c in counts]
            sizes = [c['numeric'][1] for c in counts]
            assert len(set(sizes)) == 1
            numeric_control.append(dict(model=model, loops=loops, accuracy_pct=pct['numeric'],
                correct_per_seed=correct[0] if len(set(correct)) == 1 else '/'.join(map(str, correct)),
                n_per_seed=sizes[0], seeds='/'.join(map(str, seeds)), depths='2-4', shots=1))
        if key == 'tinyllama':
            write_table(a.output, 'relationship', rows, ['loops', *ops[:3], step])
            write_table(a.output, 'arithmetic', rows, ['loops', *ops[:3], value])
        else:
            filename = 'olmo' if recurrent else f'ouro{key}'
            write_table(a.output, filename, rows, ['loops', *ops[:3], step, value])
    write_table(a.output, 'cross_model', cross_model,
                ['model', 'loops', *ops[1:], 'answer_only_mean_2to4_pct', 'arithmetic_pct', ops[0]])
    write_table(a.output, 'numeric_control', numeric_control, list(numeric_control[0]))


if __name__ == '__main__':
    main()
