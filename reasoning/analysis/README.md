# Analyses

Run from the repository root. The examples use a trained GSM checkpoint and the [GSM test set](../../README.md#generate-other-splits).

```bash
CKPT=/path/to/gsm/checkpoint
QUESTIONS=release_data/data/gsm/test.jsonl.gz
OUT=runs/analysis/gsm
```

## Generated traces and gold prefixes

Set `GREEDY` to the checkpoint’s `greedy/predictions.jsonl` for the same test questions. `generated_traces` finds the first wrong value in each solution. `gold_prefix` scores the next calculation given the correct preceding steps.

```bash
python -m reasoning.analysis.generated_traces "$QUESTIONS" "$GREEDY" "$OUT/free"
python -m reasoning.analysis.gold_prefix prepare gsm "$QUESTIONS" "$OUT/gold_cases.jsonl.gz"
python -m reasoning.analysis.gold_prefix run gsm "$OUT/gold_cases.jsonl.gz" "$CKPT" "$OUT/gold"
```

Both `gold_prefix` and `history_deletion` also support Maze and Quickselect. Use the task’s questions and checkpoint.

## Operand-value probe

The probe tests whether the model still represents an earlier value when it uses that value in a later calculation.

```bash
python -m reasoning.analysis.v_probe prepare "$QUESTIONS" "$CKPT" "$OUT/prepared"
python -m reasoning.analysis.v_probe extract "$OUT/prepared" "$CKPT" "$OUT/v"
python -m reasoning.analysis.v_probe fit "$OUT/prepared" "$OUT/v"
python -m reasoning.analysis.v_probe summarize "$OUT/prepared" "$OUT/v" "$OUT/gold/questions.jsonl"
```

## History deletion

For each eligible out-of-distribution question, pick one step and score it three times. Give the model all previous steps, remove the steps it needs, or remove the same number of unrelated steps.

```bash
python -m reasoning.analysis.history_deletion prepare gsm "$QUESTIONS" "$OUT/deletion_cases.jsonl.gz"
python -m reasoning.analysis.history_deletion run "$OUT/deletion_cases.jsonl.gz" "$CKPT" "$OUT/deletion"
```

## Omitted-value probe

Generate GSM problems at the training difficulty. For each calculation, build two prompts. One includes the step that gives the first operand its value. The other leaves that step out. Each split has equal numbers of examples for values 10–29.

```bash
python -m reasoning.analysis.residual_cases --upstream ../gsm_infinite
python -m reasoning.analysis.residual_probe release_data/analysis/residual "$CKPT" "$OUT/residual"
```

Use the same cases for all checkpoints. If your GSM training questions are stored elsewhere, pass `--train-questions PATH` so the generator can exclude them. For a small run, add `--train-per-value 8 --heldout-per-value 1 --output runs/probe-preview` to the first command and use `runs/probe-preview` as the input to the second.
