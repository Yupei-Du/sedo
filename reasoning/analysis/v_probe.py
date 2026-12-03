"""GSM OOD operand-value probe. Run from the repository root:

python -m reasoning.analysis.v_probe prepare QUESTIONS TOKENIZER PREPARED
python -m reasoning.analysis.v_probe extract PREPARED CHECKPOINT RUN
python -m reasoning.analysis.v_probe fit PREPARED RUN
python -m reasoning.analysis.v_probe summarize PREPARED RUN GOLD_QUESTIONS

Prepare once per tokenizer. Use the checkpoint's own gold-prefix questions.jsonl
for the step-level behavior table. context_bin is the lower edge in tokens
(800 means 800-899). Each checkpoint gets its own RUN directory.
"""
import argparse
import hashlib
from itertools import islice
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from safetensors.torch import load_file, save_file

from reasoning.store import read_json, records, write_json, write_records
from reasoning.tasks import gsm


EPOCHS = 300


def prepare(questions, tokenizer_path, output):
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(tokenizer_path, use_fast=True)
    rows = []

    def documents():
        for q in records(questions):
            key = q["problem"]["core_id"]
            if not 26 <= q["horizon"] <= 60:
                continue
            bucket = int(hashlib.sha256(("reference-probe-v1|" + key).encode()).hexdigest()[:8], 16) % 10
            split = "train" if bucket < 8 else "validation" if bucket == 8 else "test"
            prompt, steps, answer = gsm.render(q)
            encoded = tokenizer(prompt + "".join(line + "\n" for line in steps) + answer)
            start = len(prompt)
            prior = {}
            ids, positions = [], []
            for i, line in enumerate(steps):
                lhs, rhs, result = line.split(" = ")
                operands = rhs.split(" + ")
                if len(operands) >= 2 and len(set(operands)) == len(operands) and all(n in prior for n in operands):
                    context = encoded.char_to_token(start + len(line) - len(result))
                    end = start + len(lhs + " = ")
                    for j, name in enumerate(operands, 1):
                        end += len(name)
                        pos = encoded.char_to_token(end - 1)
                        sample_id = len(rows)
                        rows.append(dict(sample_id=sample_id, question_id=q["id"], step=i,
                                         operand_position=j, name=name, value=prior[name],
                                         dependencies=len(operands), probe_split=split, position=pos,
                                         context=context, context_bin=100 * (context // 100)))
                        ids.append(sample_id)
                        positions.append(pos)
                        end += len(" + ")
                prior[lhs] = int(result)
                start += len(line) + 1
            if ids:
                yield dict(id=q["id"], input_ids=encoded.input_ids[:positions[-1] + 1],
                           sample_ids=ids, positions=positions)

    write_records(output / "documents.jsonl.gz", documents())
    pd.DataFrame(rows).to_csv(output / "samples.csv.gz", index=False)


def extract(prepared, checkpoint, output, device):
    from transformers import AutoModelForCausalLM

    torch.backends.cuda.enable_cudnn_sdp(False)
    model = AutoModelForCausalLM.from_pretrained(
        checkpoint, torch_dtype=torch.bfloat16 if device == "cuda" else torch.float32,
        attn_implementation="sdpa").to(device).eval()
    dest = output / "features"
    dest.mkdir(parents=True, exist_ok=True)
    docs = iter(records(prepared / "documents.jsonl.gz"))
    shard = 0
    while chunk := list(islice(docs, 64)):
        features, ids = [], []
        for start in range(0, len(chunk), 4):
            batch = chunk[start:start + 4]
            rows = [torch.tensor(d["input_ids"], device=device) for d in batch]
            tokens = torch.nn.utils.rnn.pad_sequence(rows, batch_first=True)
            lengths = torch.tensor([len(row) for row in rows], device=device)
            mask = torch.arange(tokens.shape[1], device=device)[None, :] < lengths[:, None]
            layers = []

            def capture(module, inputs, values):
                layers.append(torch.cat([values[i, d["positions"]] for i, d in enumerate(batch)]))

            hooks = [layer.self_attn.v_proj.register_forward_hook(capture) for layer in model.model.layers]
            with torch.inference_mode():
                model.model(input_ids=tokens, attention_mask=mask, use_cache=False)
            for hook in hooks:
                hook.remove()
            features.append(torch.stack(layers, dim=1).cpu())
            ids.extend(i for d in batch for i in d["sample_ids"])
        save_file(dict(features=torch.cat(features), sample_id=torch.tensor(ids)),
                  str(dest / f"part_{shard:04}.safetensors"))
        shard += 1
    write_json(output / "settings.json", dict(checkpoint=str(checkpoint), prepared=str(prepared),
                                              epochs=EPOCHS, lr=.001, batch_size=2048, seed=42))


def fit(prepared, output, device):
    import torch.nn.functional as F

    torch.manual_seed(42)
    samples = pd.read_csv(prepared / "samples.csv.gz").set_index("sample_id")
    loaded = np.zeros(len(samples), dtype=bool)
    for i, path in enumerate(sorted((output / "features").glob("part_*.safetensors"))):
        part = load_file(str(path))
        if i == 0:
            _, layers, width = part["features"].shape
            features = torch.empty(len(samples), layers, width, device=device, dtype=part["features"].dtype)
        indices = samples.index.get_indexer(part["sample_id"].numpy())
        assert (indices >= 0).all()
        features[indices] = part["features"].to(device)
        loaded[indices] = True
    assert loaded.all(), "Missing V features for prepared references"
    values = torch.tensor(samples.value.to_numpy(), device=device)
    digits = torch.stack([values // 100, values // 10 % 10, values % 10], dim=1)
    train = torch.tensor(np.flatnonzero(samples.probe_split == "train"), device=device)
    val = torch.tensor(np.flatnonzero(samples.probe_split == "validation"), device=device)
    mean = torch.zeros(layers, width, device=device)
    square = torch.zeros_like(mean)
    for ids in train.split(2048):
        x = features[ids].float()
        mean += x.sum(0)
        square += x.square().sum(0)
    mean /= len(train)
    scale = (square / len(train) - mean.square()).clamp_min(1e-8).sqrt()

    weight = torch.nn.Parameter(torch.zeros(layers, width, 30, device=device))
    bias = torch.nn.Parameter(torch.zeros(layers, 30, device=device))
    optimizer = torch.optim.Adam([weight, bias], lr=.001)
    best_weight, best_bias = weight.detach().clone(), bias.detach().clone()
    best_loss = torch.full((layers, 3), float("inf"), device=device)
    best_epoch = torch.zeros(layers, 3, dtype=torch.long, device=device)

    def logits(ids, w, b):
        x = (features[ids].float() - mean) / scale
        return (torch.einsum("nlf,lfc->nlc", x, w) + b).reshape(-1, layers, 3, 10)

    def losses(pred, ids):
        targets = digits[ids, None, :].expand(-1, layers, -1)
        return F.cross_entropy(pred.flatten(0, 2), targets.reshape(-1),
                               reduction="none").reshape_as(targets).mean(0)

    history = []
    for epoch in range(1, EPOCHS + 1):
        for ids in train[torch.randperm(len(train), device=device)].split(2048):
            loss = losses(logits(ids, weight, bias), ids).sum() + .5e-4 * weight.square().sum()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        if epoch % 10:
            continue
        with torch.no_grad():
            ce = sum(losses(logits(ids, weight, bias), ids) * len(ids) for ids in val.split(2048)) / len(val)
            improved = ce < best_loss
            best_epoch[improved] = epoch
            best_loss = torch.minimum(ce, best_loss)
            columns = improved.repeat_interleave(10, dim=1)
            best_weight = torch.where(columns[:, None, :], weight, best_weight)
            best_bias = torch.where(columns, bias, best_bias)
            correct = sum((logits(ids, best_weight, best_bias).argmax(-1) == digits[ids, None, :])
                          .all(-1).sum(0) for ids in val.split(2048))
            accuracy = (100 * correct / len(val)).tolist()
            history.append(dict(epoch=epoch, validation_ce=ce.tolist(), integer_accuracy_pct=accuracy))
            print(f"Epoch {epoch}: best validation integer accuracy {max(accuracy):.2f}%", flush=True)
    write_json(output / "history.json", history)
    settings_path = output / "settings.json"
    settings = read_json(settings_path) if settings_path.exists() else {}
    write_json(settings_path, dict(settings, epochs=EPOCHS, lr=.001, validation_interval=10,
                                   batch_size=2048, l2=.0001, seed=42))
    save_file(dict(weight=best_weight.cpu(), bias=best_bias.cpu(), mean=mean.cpu(), scale=scale.cpu(),
                   best_epoch=best_epoch.cpu(), validation_loss=best_loss.cpu()), str(output / "probe.safetensors"))
    with torch.no_grad():
        predicted = [logits(ids, best_weight, best_bias).argmax(-1).short().cpu()
                     for ids in torch.arange(len(samples), device=device).split(2048)]
    save_file(dict(digits=torch.cat(predicted), sample_id=torch.tensor(samples.index.to_numpy())),
              str(output / "predictions.safetensors"))


def summarize(prepared, output, gold):
    samples = pd.read_csv(prepared / "samples.csv.gz").set_index("sample_id")
    pred = load_file(str(output / "predictions.safetensors"))
    indices = pd.Index(pred["sample_id"].numpy()).get_indexer(samples.index)
    assert (indices >= 0).all()
    values = samples.value.to_numpy()
    truth = np.stack([values // 100, values // 10 % 10, values % 10], axis=1)
    digits = pred["digits"].numpy()[indices] == truth[:, None, :]
    exact = digits.all(-1)
    val = samples.probe_split.eq("validation")
    test = samples.probe_split.eq("test")
    selected = exact[val].sum(0).argmax()
    rows = []
    for i in range(exact.shape[1]):
        rows.append(dict(layer=i+1, validation_accuracy_pct=100*exact[val, i].mean(),
                         test_accuracy_pct=100*exact[test, i].mean(), references=int(test.sum()),
                         correct=int(exact[test, i].sum()), **dict(zip(
                             ["hundreds_pct", "tens_pct", "units_pct"], 100*digits[test, i].mean(0)))))
    pd.DataFrame(rows).to_csv(output / "layers.csv", index=False)
    refs = samples[test].assign(decoded=exact[test, selected])
    write_json(output / "summary.json", dict(selected_layer=int(selected)+1, questions=refs.question_id.nunique(),
                                             **rows[selected]))
    for key in ["context_bin", "dependencies"]:
        table = refs.groupby(key).decoded.agg(references="size", correct="sum")
        table.assign(accuracy_pct=100*table.correct/table.references).to_csv(output / f"{key}.csv")

    steps = refs.groupby(["question_id", "step"]).decoded.all().rename("all_decoded").to_frame()
    qids = set(refs.question_id)
    scores = {(q["id"], line["step_index"]): line["result_correct"] for q in records(gold)
              if q["id"] in qids for line in q["lines"]}
    steps["result_correct"] = [scores[key] for key in steps.index]
    table = steps.groupby("all_decoded").result_correct.agg(steps="size", correct="sum")
    table.assign(accuracy_pct=100*table.correct/table.steps).to_csv(output / "behavior.csv")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    for command, names in [("prepare", ["questions", "tokenizer", "prepared"]),
                           ("extract", ["prepared", "checkpoint", "output"]),
                           ("fit", ["prepared", "output"]), ("summarize", ["prepared", "output", "gold"])]:
        sub = commands.add_parser(command)
        for name in names:
            sub.add_argument(name, type=Path)
        if command in ("extract", "fit"):
            sub.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    args = parser.parse_args()
    if args.command == "prepare":
        prepare(args.questions, args.tokenizer, args.prepared)
    elif args.command == "extract":
        extract(args.prepared, args.checkpoint, args.output, args.device)
    elif args.command == "fit":
        fit(args.prepared, args.output, args.device)
    else:
        summarize(args.prepared, args.output, args.gold)
