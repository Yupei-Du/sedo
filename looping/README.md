# Looped language models

Follow the [setup instructions](../README.md#setup) and run these commands from the repository root.

### Predict arithmetic answers

**Ouro-1.4B**

```bash
python -m looping.ouro_inference --loops 2 --limit 8
```

Predictions are saved in `runs/looping/ouro/14b/answer/r2/first-8/predictions.jsonl`. Omit `--limit` to run the full set.

**Recurrent TinyLlama and OLMo** (use `--model olmo` for OLMo)

```bash
python -m looping.retro_inference --model tinyllama --loops 2 --limit 8
```

### Predict the next GSM-Infinite step

Clone [GSM-Infinite](../README.md#generate-other-splits) into `../gsm_infinite`.

```bash
python -m looping.scale_data
python -m looping.ouro_inference --suite gold --loops 2
```

### Plot your results

Run both suites (`--suite answer` and `--suite gold`) without `--limit`.

- **TinyLlama and OLMo:** run 1, 2, 4 and 8 loops with each `--seed` (42, 43 and 44).
- **Ouro:** run both sizes (`--model 14b` and `--model 26b`) with 1, 2, 3 and 4 loops.

```bash
python -m looping.results --source-root release_data/looping/suites --retro-results runs/looping/retro --ouro-results runs/looping/ouro --output runs/looping/tables
python -m looping.plot runs/looping/tables runs/looping/figures
```

Figure 7. Direct arithmetic accuracy versus accuracy on the next GSM-Infinite calculation given the correct preceding steps.

<p align="center">
  <img src="../assets/looped-models.png" width="560" alt="Across four models and their loop counts, answer-only accuracy on arithmetic problems with two to four operations correlates with accuracy on one step of a written solution (Pearson r = 0.846).">
</p>
