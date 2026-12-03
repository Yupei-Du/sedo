# DEPO

In DEPO, the model follows a chain of links and predicts the final node. The trainer generates questions on the fly and saves the evaluation set in `release_data/depo/`.

The Canon layers are adapted from Zeyuan Allen-Zhu’s [PhysicsLM4 implementation](https://github.com/facebookresearch/PhysicsLM4/tree/main/huggingface).

Run from the repository root after [setup](../README.md#setup).

```bash
python -m depo.train --config depo/configs/canon_sedo.yaml
python -m depo.train --config depo/configs/canon_sedo.yaml --eval-only --eval-split val
```

The [12 configs](configs) cover Canon-Llama and GPT2-RoPE with six methods each (answer-only, Full-fade, SeDo, MTP, FSP and iCoT-SI). Each uses one GPU, a batch size of 128 and 150,000 training steps. Checkpoints go in `runs/depo/<configuration>/`. Run the same training command to resume.
