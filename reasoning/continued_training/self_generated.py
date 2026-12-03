"""Collect verified solutions from the Full checkpoint and prepare paired continuation runs.

python -m reasoning.continued_training.self_generated --task maze --data-root RELEASE_DATA --output WORK
python -m reasoning.train --config WORK/maze/configs/full.json
python -m reasoning.train --config WORK/maze/configs/sedo.json
"""
import argparse
from itertools import islice
from math import ceil
from pathlib import Path
import random

import numpy as np

from reasoning.config import configuration
from reasoning.masks import step_masks
from reasoning.prepare import budget_order, pack_count, tokenizer_metadata
from reasoning.store import records, read_json, seed_for, write_arrow, write_json, write_records
from reasoning.tasks import TASKS
from reasoning.tokenize import encode_record, features, mask_features
from reasoning.views import view_length


METHODS = ('full', 'sedo')
UPDATES = 20_000
VIEWS = 8
PILOT_QUESTIONS = {'maze': 1730, 'quickselect': 1890, 'gsm': 6910}


def accepted_solution(task, question, text):
    """Keep the generated steps and answer. The teacher supplies only the prompt and checks."""
    row = dict(question)
    if task == 'maze':
        from .maze_trace import parse_maze_completion, parse_maze_answer, maze_trace_domain_diagnostics

        parsed = parse_maze_completion(text)
        path = parse_maze_answer(parsed.answer)
        if not (parsed.valid_trace and maze_trace_domain_diagnostics(parsed, row['problem'])['valid']
                and TASKS[task].score(row, text)['correct'] and len(path) == len(row['answer'])):
            return None
        row.update(steps=list(parsed.events), answer=path)
    elif task == 'quickselect':
        from .quickselect_trace import parse_quickselect_trace

        trace = parse_quickselect_trace(text)
        if not (trace['valid'] and trace['operation_count'] and TASKS[task].score(row, text)['strict_correct']):
            return None
        steps = trace['events'][:-1]
        end = trace['events'][-1]
        row.update(steps=steps, answer=dict(value=end['value'], array=end['values']))
    else:
        from reasoning.analysis.generated_traces import analyze_trace, gsm_variables

        if not TASKS[task].score(row, text)['correct']:
            return None
        calculations = analyze_trace(text, gsm_variables(question))
        if not calculations or any(not c['correct'] or not c['consistent'] for c in calculations):
            return None
        row['steps'] = [dict(text=c['line']) for c in calculations]
    return row


def slot_lengths(encoded):
    full = encoded['length']
    masks = step_masks(encoded['id'], len(encoded['step_spans']))
    return [full] * 4 + [view_length(encoded, 'sedo', mask) for mask in masks]


def generate_batch(task, questions, checkpoint_model, tokenizer, settings):
    """Schedule unresolved questions together; make at most eight attempts per question."""
    from vllm import SamplingParams

    pending = list(range(len(questions)))
    accepted = {}
    for attempt in range(1, 9):
        if not pending:
            break
        prompts = [TASKS[task].render(questions[i])[0] for i in pending]
        params = [SamplingParams(temperature=1.0, top_p=1.0, top_k=-1, max_tokens=settings['max_new_tokens'],
                                 seed=seed_for(42, questions[i]['id'], attempt) % (2**31)) for i in pending]
        outputs = checkpoint_model.generate(prompts, params, use_tqdm=False)
        for i, output in zip(pending, outputs, strict=True):
            result = output.outputs[0]
            if result.finish_reason == 'length':
                continue
            row = accepted_solution(task, questions[i], result.text)
            if row is None:
                continue
            encoded = encode_record(row, tokenizer, TASKS[task].render)
            if encoded['length'] <= settings['capacity']:
                row.update(completion=result.text, attempt=attempt, slot_lengths=slot_lengths(encoded))
                accepted[i] = row
        pending = [i for i in pending if i not in accepted]
    return [accepted[i] for i in sorted(accepted)]


def pack_orders(lengths, capacity, target, seed, extra_slots=0):
    """Next-fit over one shared permutation. Stop at exactly target packs in each arm."""
    if not lengths:
        return {}, {method: 0 for method in METHODS}
    matrix = np.asarray(lengths, dtype=np.int32)
    order = np.random.default_rng(seed).permutation(matrix.size)
    orders, counts = {}, {}
    for method in METHODS:
        flat = np.repeat(matrix[:, 0], VIEWS) if method == 'full' else matrix.ravel()
        count = pack_count(flat[order].tolist(), capacity)
        counts[method] = count
        if count == target:
            orders[method] = order
        elif count > target or 0 < target - count <= extra_slots:
            prefix = budget_order(flat, capacity, target, seed)
            if len(prefix) <= len(order) + extra_slots:
                orders[method] = prefix
    return orders, counts


def shuffled_pilot(pool, size):
    # iter_pool cycles through every horizon and template/rank stratum in turn.
    questions = list(islice(pool, size))
    random.Random(43).shuffle(questions)
    yield from questions
    yield from pool


def forecast_questions(questions, accepted, counts, target, pilot):
    """Additional raw questions at the observed yield of the slower-filling arm."""
    packs = min(counts.values())
    if not packs:
        return pilot
    acceptance = accepted / questions
    packs_per_solution = packs / accepted
    return ceil(1.10 * (target - packs) / (acceptance * packs_per_solution))


def prepare(task, folder, checkpoint_path, tokenizer, orders, counts, question_count, updates):
    folder = Path(folder)
    data = folder / 'bank'
    batches = [p.parent / 'accepted.jsonl.gz' for p in sorted((folder / 'batches').glob('*/progress.json'))]
    def accepted():
        for batch in batches:
            yield from records(batch)

    cache = data / 'cache' / task
    token_dir = cache / 'tokens/qwen'
    write_arrow(token_dir / 'selected.arrow',
                (encode_record(row, tokenizer, TASKS[task].render) for row in accepted()), features())
    tokenizer.save_pretrained(token_dir / 'tokenizer')
    write_json(token_dir / 'metadata.json', tokenizer_metadata(tokenizer))
    write_arrow(cache / 'masks/step/group1_p03_s42.selected.arrow',
                (dict(id=r['id'], masks=step_masks(r['id'], len(r['steps']))) for r in accepted()), mask_features())
    count = sum(read_json(p.parent / 'progress.json')['accepted'] for p in batches)
    write_json(data / 'data' / task / 'selection.json', dict(base_rows=list(range(count)), fresh_rows=[]))
    for method in METHODS:
        order_path = folder / f'{method}_order.npy'
        np.save(order_path, orders[method])
        config = configuration(task, 'qwen06', method, VIEWS, data)
        config.update(model=str(checkpoint_path), order_path=str(order_path), max_steps=updates,
                      output_dir=str(folder / 'runs' / method), learning_rate=5e-6,
                      microbatch=(16 if task == 'gsm' else 4), warmup_steps=1000,
                      snapshot_steps=[updates], validation_steps=[updates], test_steps=[updates])
        write_json(folder / 'configs' / f'{method}.json', config)
    write_json(folder / 'complete.json', dict(task=task, checkpoint=str(checkpoint_path), questions=question_count,
               accepted=count, available_packs=counts, trained_packs=updates * config['global_batch'],
               slots_used={m: len(orders[m]) for m in METHODS},
               repeated_slots={m: max(0, len(orders[m]) - VIEWS * count) for m in METHODS}, updates=updates))


def collect(task, data_root, work, batch_size, updates, *, pilot_only=False, shard=None):
    from transformers import AutoTokenizer
    from reasoning.continued_training.pool import checkpoint, iter_pool

    folder = Path(work).resolve() / task
    checkpoint_path = Path(checkpoint(data_root, task, 'full')).resolve()
    settings = configuration(task, 'qwen06', 'full', VIEWS, data_root)
    run_settings = dict(task=task, checkpoint=str(checkpoint_path), data_root=str(data_root),
                        updates=updates, batch_size=batch_size, temperature=1.0, top_p=1.0, seed=42)
    run_path = folder / 'settings.json'
    if run_path.exists() and read_json(run_path) != run_settings:
        raise ValueError('Different collection settings: use a new output directory.')
    if not run_path.exists():
        write_json(run_path, run_settings)
    if (folder / 'complete.json').exists() or (pilot_only and (folder / 'pilot.json').exists()):
        return
    batches = folder / 'batches'
    target = updates * settings['global_batch']
    pilot = max(1, ceil(PILOT_QUESTIONS[task] * updates / UPDATES))
    stop = pilot
    question_count = first_batch = 0
    completed = sorted(batches.glob('*/progress.json'))
    forecast_path = folder / 'forecast.json'
    if shard is not None:
        report = read_json(folder / 'pilot.json')
        assert report['observed_questions'] == pilot
        additional = report['additional_questions']
        first_half = (additional + 1) // 2
        question_count = pilot if shard == 1 else pilot + first_half
        stop = pilot + (first_half if shard == 1 else additional)
        # Both jobs read the same ordered pool and own disjoint question and batch ranges.
        first_batch = ceil(pilot / batch_size) + (0 if shard == 1 else ceil(first_half / batch_size))
        end_batch = first_batch + ceil((stop - question_count) / batch_size)
        completed = [p for p in completed if first_batch <= int(p.parent.name) < end_batch]
        print(f'{task} shard {shard}: questions [{question_count}, {stop}), batches [{first_batch}, {end_batch})', flush=True)
    else:
        previous_path = forecast_path if forecast_path.exists() else folder / 'pilot.json'
        if previous_path.exists():
            previous = read_json(previous_path)
            stop = previous['observed_questions'] + previous['additional_questions']

    lengths = []
    for index, progress in enumerate(completed, first_batch):
        state = read_json(progress)
        if int(progress.parent.name) != index or state.get('start', question_count) != question_count:
            raise ValueError(f'Non-contiguous completed batches at {progress}')
        if shard is None:
            lengths.extend(np.load(progress.parent / 'lengths.npy').tolist())
        question_count += state['questions']
    tokenizer = AutoTokenizer.from_pretrained(checkpoint_path)
    model = None
    batch_index = first_batch + len(completed)
    while True:
        if question_count >= stop:
            if shard is not None:
                print(f'Finished {task} shard {shard} at question {question_count}', flush=True)
                return
            # After the forecast, allow up to one question's eight slots at the tail.
            extra_slots = VIEWS if question_count > pilot else 0
            orders, counts = pack_orders(lengths, settings['capacity'], target, settings['seed'], extra_slots)
            print(f'{question_count} questions, {len(lengths)} accepted; {counts} / {target} packs', flush=True)
            ready = len(orders) == len(METHODS)
            draw = 0 if ready else forecast_questions(question_count, len(lengths), counts, target, pilot)
            forecast = dict(observed_questions=question_count, accepted=len(lengths),
                            acceptance_rate=len(lengths) / question_count, packs=counts,
                            target_packs=target, additional_questions=draw)
            if question_count == pilot:
                write_json(folder / 'pilot.json', forecast)
                if pilot_only:
                    print(f'Pilot complete: {forecast}', flush=True)
                    return
            if ready:
                break
            write_json(forecast_path, forecast)
            print(f'Collection forecast: {forecast}', flush=True)
            stop = question_count + draw
        if model is None:
            from reasoning.evaluate import configure_vllm_devices

            configure_vllm_devices()
            from vllm import LLM
            model = LLM(model=str(checkpoint_path), dtype='bfloat16', seed=42, max_model_len=settings['max_model_len'])
            pool = iter_pool(task, data_root, seed=43)
            if question_count < pilot:
                pool = shuffled_pilot(pool, pilot)
            for _ in islice(pool, question_count):  # Resume after the last saved batch.
                pass
        questions = list(islice(pool, min(batch_size, stop - question_count)))
        if not questions:
            raise RuntimeError('Shallow-OOD question pool exhausted.')
        if question_count >= pilot:
            random.Random(seed_for(43, 'question-order', question_count)).shuffle(questions)
        accepted = generate_batch(task, questions, model, tokenizer, settings)
        part = batches / f'{batch_index:06d}'
        write_records(part / 'accepted.jsonl.gz', accepted)
        batch_lengths = [row['slot_lengths'] for row in accepted]
        np.save(part / 'lengths.npy', np.asarray(batch_lengths, dtype=np.int32))
        write_json(part / 'progress.json', dict(start=question_count, questions=len(questions), accepted=len(accepted)))
        question_count += len(questions)
        if shard is None:
            lengths.extend(batch_lengths)
        print(f'Batch {batch_index}: accepted {len(accepted)}/{len(questions)}, reached {question_count}/{stop}', flush=True)
        batch_index += 1

    del model
    prepare(task, folder, checkpoint_path, tokenizer, orders, counts, question_count, updates)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--task', required=True, choices=TASKS)
    parser.add_argument('--data-root', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--batch-size', type=int, default=2048, help='maximum new questions per vLLM batch')
    parser.add_argument('--updates', type=int, default=UPDATES)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--shard', type=int, choices=(1, 2), help='collect this half of the pilot forecast and stop')
    mode.add_argument('--pilot-only', action='store_true', help='save the 10% pilot and its forecast, then stop')
    args = parser.parse_args()
    collect(args.task, args.data_root.resolve(), args.output, args.batch_size, args.updates, pilot_only=args.pilot_only, shard=args.shard)


if __name__ == '__main__':
    main()
