# Continued training on shallow OOD questions

Run these commands from the repository root. The paper starts from Qwen3-0.6B-Base checkpoints. Put each starting checkpoint (including `complete.json`) in `release_data/checkpoints/<task>/<method>/`, or create a symlink there.

Generate the train, validation and test splits so continued training can exclude those questions. The [Maze example](../../README.md) covers train and test.

```bash
python -m reasoning.generate --task maze --split validation --workers 8
```

## Verified self-generated traces

The Full model generates solutions with vLLM. Full and SeDo then train on the same verified solutions for 20,000 steps.

```bash
python -m reasoning.continued_training.self_generated --task maze --data-root release_data --output runs/self_generated
python -m reasoning.train --config runs/self_generated/maze/configs/full.json
python -m reasoning.train --config runs/self_generated/maze/configs/sedo.json
python -m reasoning.continued_training.evaluate --root release_data --work runs/self_generated --task maze --method sedo
```

Evaluation compares each continued model with its starting Full checkpoint. For GSM, [clone GSM-Infinite](../../README.md#generate-other-splits) into `../gsm_infinite`.

## GRPO

GRPO requires FlashAttention 2 in addition to the [main dependencies](../../README.md#setup). Full and SeDo use the same 32,000 questions, eight answers per question and 2,000 training steps. Use `--method sedo` to start from SeDo.

```bash
python -m pip install flash-attn==2.8.3 --no-build-isolation
python -m reasoning.continued_training.pool --root release_data --task maze --output runs/grpo/maze_pool.jsonl.gz
python -m reasoning.continued_training.grpo prepare --root release_data --task maze --work runs/grpo --pool runs/grpo/maze_pool.jsonl.gz
python -m reasoning.continued_training.grpo train --root release_data --task maze --work runs/grpo --method full
python -m reasoning.continued_training.grpo evaluate --root release_data --task maze --work runs/grpo --method full
```

For multiple GPUs, launch the training step with `torchrun --standalone --nproc-per-node=N --module reasoning.continued_training.grpo train`. Keep the training arguments and add `--gpus N`. Evaluation reports greedy accuracy and pass@16 separately for the original training difficulty and the two harder ranges.
