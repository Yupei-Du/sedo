"""Official Ouro greedy generation over the paired arithmetic and gold suites."""
import argparse
import json
from pathlib import Path
import time
from looping.ouro_data import MODELS
from looping.batch_inference import batches, generate_batch
from looping.scoring import integer_metrics, rescore
from looping.data_io import SOURCES, completed_predictions, prediction_cases, write_json


def main():
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model', choices=MODELS, default='14b')
    p.add_argument('--data', type=Path, help='Use previously tokenized suites')
    p.add_argument('--output', type=Path)
    p.add_argument('--limit', type=int, help='Run the first N prompts')
    p.add_argument('--suite', choices=SOURCES, default='answer')
    p.add_argument('--loops', type=int, choices=range(1, 5), default=1)
    p.add_argument('--batch-size', type=int, default=8)
    a = p.parse_args()
    if a.loops < 1 or (a.batch_size is not None and a.batch_size < 1):
        p.error("loop count and batch size must be positive")
    if a.limit is not None and a.limit < 1:
        p.error("--limit must be positive")
    if a.output is None:
        folder = Path("runs/looping") / "ouro" / a.model / a.suite
        a.output = folder / f"r{a.loops}"
        if a.limit is not None:
            a.output = a.output / f"first-{a.limit}"

    torch.manual_seed(42)
    name = MODELS[a.model]
    tok = AutoTokenizer.from_pretrained(name)
    source = a.data / a.model / a.suite if a.data is not None else None
    cases, records = prediction_cases(a.model, a.suite, tok, a.limit, source=source)
    settings = dict(model=name, suite=a.suite, loops=a.loops, seed=42)
    done = completed_predictions(a.output, cases, settings)
    path = a.output / 'predictions.jsonl'
    if len(done) == len(cases) and (a.output / 'COMPLETE.json').exists():
        return
    model = AutoModelForCausalLM.from_pretrained(name, trust_remote_code=True,
                torch_dtype=torch.bfloat16, attn_implementation='sdpa').eval().cuda()
    if any(c['prompt_tokens'] + c['budget'] > model.config.max_position_embeddings for c in cases):
        raise ValueError("A prompt and its completion budget exceed the model context length")
    print(f"Loaded {name} for {len(cases)} prompts at {a.loops} recurrent steps", flush=True)
    with path.open('a') as handle:
        for group in batches([c for c in cases if c['case_id'] not in done], a.batch_size):
            start = time.monotonic()
            rows = generate_batch(model, tok, group, a.loops, family='ouro')
            for c, row in zip(group, rows):
                row.pop('state_seed', None)
                row.update(prompt=c['prompt'], gold=c['gold'])
                row['seed'] = 42
                row['metrics'] = rescore(records[c['source_id']], c, row) if c['condition'] == 'step' else integer_metrics(c, row)
                handle.write(json.dumps(row) + '\n')
                done.add(c['case_id'])
            handle.flush()
            print(f'PROGRESS {len(done)}/{len(cases)} R={a.loops} B={len(group)} seconds={time.monotonic()-start:.3f}', flush=True)
    assert len(done) == len(cases)
    write_json(a.output / 'COMPLETE.json', dict(predictions=len(done)))


if __name__ == '__main__':
    main()
