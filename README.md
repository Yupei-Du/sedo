# SeDo

Code for [SeDo: Learning to Reason Implicitly Improves Explicit Reasoning on Harder Problems](https://arxiv.org/abs/2612.01625).

Step Dropout (SeDo) trains on complete reasoning traces and on copies with some steps randomly removed.

<p align="center">
  <img src="assets/overview.png" width="460" alt="During training on easier problems, SeDo randomly omits steps so the model learns to infer them. On harder problems, it achieves higher accuracy than training on complete traces alone.">
</p>

## Setup

Install the required packages with Python 3.12 and CUDA 12.9.

```bash
python -m pip install -r requirements.txt
```

## Data

Prepare Maze training data for Qwen3-1.7B-Base.

```bash
python -m reasoning.generate --task maze --split train --workers 8 --qwen-tokenizer Qwen/Qwen3-1.7B-Base
python -m reasoning.prepare --root release_data --task maze tokens --key qwen --tokenizer Qwen/Qwen3-1.7B-Base
python -m reasoning.prepare --root release_data --task maze masks
```

To preview ten questions, run `python -m reasoning.generate --task maze --split test --count 10 --root runs/preview`.

## Training

Train SeDo with four complete and four partial traces per question. In each partial trace, each step has a 30% chance of being dropped.

```bash
python -m reasoning.train --config configs/maze_qwen17_sedo.json
```

To train on complete traces only, use [maze_qwen17_full.json](configs/maze_qwen17_full.json). Both runs train for 80,000 steps and save checkpoints under `runs/`.

## Evaluation

```bash
python -m reasoning.generate --task maze --split test --workers 8
python -m reasoning.evaluate --config configs/maze_qwen17_sedo.json \
  --checkpoint runs/maze_qwen17_sedo/snapshots/step-080000 \
  --split test --output runs/eval/maze_qwen17_sedo/test --greedy
```

For pass@16, replace `--greedy` with `--samples 16`.

## Generate other splits

The generator supports Maze, Quickselect and GSM-Infinite. Use `--split train`, `validation` or `test`. It saves questions to `release_data/data/<task>/<split>.jsonl.gz`. For Fresh-Full training data, add `--with-fresh`.

Generate the GSM-Infinite test set.

```bash
git clone https://github.com/Infini-AI-Lab/gsm_infinite.git ../gsm_infinite
python -m reasoning.generate --task gsm --split test --upstream ../gsm_infinite --workers 8
```

## Other experiments

- [DEPO](depo/README.md)
- [Looped Transformers](looping/README.md)
- [Trace analyses and probes](reasoning/analysis/README.md)
- [Continued training](reasoning/continued_training/README.md)

## License

SeDo code is released under the [MIT License](LICENSE). Third-party licenses for the DEPO implementation are included in [depo/licenses](depo/licenses).
