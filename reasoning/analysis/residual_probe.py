"""GSM ID residual probe and joint all-layer LEACE at the last '='.

python -m reasoning.analysis.residual_probe DATA CHECKPOINT OUTPUT [--device cpu]

Generate DATA with python -m reasoning.analysis.residual_cases, then run once per checkpoint.
"""
import argparse
import math
from contextlib import ExitStack
from functools import partial
from pathlib import Path

import pandas as pd
import torch
import torch.nn.functional as F

from reasoning.store import records, write_json


def expression_value(expr, values):
    op = expr["op"]
    if op == "literal":
        return expr["value"]
    if op == "ref":
        return values[expr["node_id"]]
    args = [expression_value(arg, values) for arg in expr["args"]]
    if op == "add":
        return sum(args)
    if op == "mul":
        return math.prod(args)
    assert op == "sub" and len(args) == 2
    return args[0] - args[1]


def load_cases(data):
    # Replay each template's saved numbers to recover the downstream answer.
    templates = {}
    for row in records(data / "templates.jsonl"):
        graph = row["record"]
        nodes = {n["node_id"]: n["expression"] for n in graph["nodes"]}
        templates[row["template_id"]] = [(i, nodes[i]) for i in graph["topological_order"]]
    cases = []
    for row in records(data / "cases.jsonl"):
        values = {}
        for node, expr in templates[row["template_id"]]:
            if node in row["assignment"]:
                number = dict(op="literal", value=row["assignment"][node])
                # Numeric slots are either a leaf or the leading coefficient.
                expr = number if expr["op"] == "literal" else dict(expr, args=[number, *expr["args"][1:]])
            values[node] = expression_value(expr, values)
        value = row["value"]
        result = values[row["target"]["consumer_node_id"]]
        assert values[row["target"]["target_node_id"]] == value != result
        cases.append(dict(case_id=row["case_id"], split=row["split"], value=value, result=result,
                          present=row["prefixes"][0], omitted=row["prefixes"][1]))
    return cases


def encode(case, condition, tokenizer):
    prefix = case[condition]
    assert prefix.endswith("=")
    result = str(case["result"])
    text = prefix + " " + result + "\n" if case["split"] == "probe_test" else prefix
    encoded = tokenizer(text, add_special_tokens=True, return_offsets_mapping=True)
    boundary = encoded.char_to_token(len(prefix) - 1)
    assert encoded.offset_mapping[boundary][1] == len(prefix)
    # A number token may include its leading space. Ignore separate separator tokens.
    digits = [i for i, (a, b) in enumerate(encoded.offset_mapping)
              if b > len(prefix) + 1 and a < len(prefix) + 1 + len(result)]
    if case["split"] == "probe_test":
        assert digits
    return torch.tensor(encoded.input_ids), boundary, digits


@torch.no_grad()
def forward(model, documents, read_layers, edits=None):
    """Apply every requested edit in one forward; collect post-edit block outputs."""
    layers = model.model.layers
    features = None
    hits = []
    for start in range(0, len(documents), 4):
        batch = documents[start:start + 4]
        ids = torch.nn.utils.rnn.pad_sequence([d[0] for d in batch], batch_first=True).to(model.device)
        rows = torch.arange(len(batch), device=model.device)
        positions = torch.tensor([d[1] for d in batch], device=model.device)
        lengths = torch.tensor([len(d[0]) for d in batch], device=model.device)
        mask = torch.arange(ids.size(1), device=model.device) < lengths[:, None]
        selected = []

        def at_boundary(layer, module, inputs, output):
            hidden = output[0] if isinstance(output, tuple) else output
            x = hidden[rows, positions]
            if edits is not None:
                mean, left, right = edits[layer]
                x = x.to(mean.dtype)
                x = (x - ((x - mean) @ right) @ left.T).to(hidden.dtype)
                hidden[rows, positions] = x
            if layer in read_layers:
                selected.append(x)

        with ExitStack() as stack:
            for layer, block in enumerate(layers, 1):
                stack.enter_context(block.register_forward_hook(partial(at_boundary, layer)))
            # Compute native LM logits only at positions preceding a scored digit.
            predictors = sorted({i - 1 for _, _, digits in batch for i in digits})
            if predictors:
                keep = torch.tensor(predictors, device=model.device)
                logits = model(input_ids=ids, attention_mask=mask, use_cache=False, logits_to_keep=keep).logits
                pred = logits.argmax(-1)
                for row, (_, _, digits) in enumerate(batch):
                    if digits:
                        cols = [predictors.index(i - 1) for i in digits]
                        hits.append(bool((pred[row, cols] == ids[row, digits]).all()))
            else:
                model.model(input_ids=ids, attention_mask=mask, use_cache=False)
        if selected:
            x = torch.stack(selected, dim=1).cpu()
            if features is None:
                features = x.new_empty(len(documents), *x.shape[1:])
            features[start:start + len(batch)] = x
    return features, hits


def fit_probe(hidden, labels, split, device):
    """One 20-way linear readout. Only validation CE selects its weights."""
    x = hidden.to(device=device, dtype=torch.float32)
    train, val, test = (split[k].to(device) for k in ("probe_train", "probe_val", "probe_test"))
    y = labels.to(device)
    variance, mean = torch.var_mean(x[train], dim=0, unbiased=False)
    scale = variance.clamp_min(1e-8).sqrt()
    x = (x - mean) / scale
    clf = torch.nn.Linear(x.shape[1], 20, device=device)
    torch.nn.init.zeros_(clf.weight)
    torch.nn.init.zeros_(clf.bias)
    adam = torch.optim.Adam(clf.parameters(), lr=.001)
    generator = torch.Generator(device=device).manual_seed(42)
    best_ce = math.inf
    for epoch in range(1, 301):
        order = train[torch.randperm(len(train), generator=generator, device=device)]
        for indices in order.split(2048):
            loss = F.cross_entropy(clf(x[indices]), y[indices]) + .00005 * clf.weight.square().sum()
            adam.zero_grad()
            loss.backward()
            adam.step()
        if epoch % 10 == 0:
            with torch.no_grad():
                ce = F.cross_entropy(clf(x[val]), y[val]).item()
                if ce < best_ce:
                    best_ce, best_epoch = ce, epoch
                    weight, bias = clf.weight.detach().clone(), clf.bias.detach().clone()
    hits = F.linear(x[test], weight, bias).argmax(-1) == y[test]
    rates = [hits[y[test] == v].float().mean() for v in y[test].unique()]
    return dict(epoch=best_epoch, validation_ce=best_ce, n=len(test), correct=int(hits.sum()),
                accuracy_pct=100*hits.float().mean().item(), macro_accuracy_pct=100*torch.stack(rates).mean().item())


def fit_leace(hidden, labels):
    """Whiten, remove directions correlated with the value, then unwhiten."""
    x = hidden.double()
    mean = x.mean(0)
    x = x - mean
    # The last centered one-hot column is the negative sum of the other 19.
    z = F.one_hot(labels, 20)[:, :19].double()
    cross = x.T @ (z - z.mean(0))
    eigen, basis = torch.linalg.eigh(x.T @ x)
    keep = eigen > eigen[-1] * x.shape[1] * torch.finfo(x.dtype).eps
    basis, scale = basis[:, keep], eigen[keep].sqrt()
    directions, singular, _ = torch.linalg.svd((basis.T @ cross) / scale[:, None], full_matrices=False)
    directions = directions[:, singular > singular.max() * 1e-8]
    left = (basis * scale) @ directions
    right = (basis / scale) @ directions
    return mean, left, right


def run(data, checkpoint, output, device):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    cases = load_cases(data)
    tokenizer = AutoTokenizer.from_pretrained(checkpoint, use_fast=True)
    torch.backends.cuda.enable_cudnn_sdp(False)
    model = AutoModelForCausalLM.from_pretrained(checkpoint, attn_implementation="sdpa",
                torch_dtype=torch.bfloat16 if device == "cuda" else torch.float32).to(device).eval()
    layers = list(range(1, len(model.model.layers) + 1))
    readout = sorted(set([4, 8, 12, 16, 20, 24, 27, layers[-1]]) & set(layers))
    labels = torch.tensor([c["value"] - 10 for c in cases])
    split = {s: torch.tensor([i for i, c in enumerate(cases) if c["split"] == s])
             for s in ("probe_train", "probe_val", "probe_test")}
    train = split["probe_train"]
    test = split["probe_test"].tolist()
    output.mkdir(parents=True, exist_ok=True)
    probes, behavior = [], []
    for condition in ("present", "omitted"):
        docs = [encode(c, condition, tokenizer) for c in cases]
        raw, baseline = forward(model, docs, layers)
        erasers = {}
        for i, layer in enumerate(layers):
            h = raw[:, i]
            probes.append(dict(condition=condition, mode="baseline", layer=layer,
                               **fit_probe(h, labels, split, device)))
            erasers[layer] = fit_leace(h[train].to(device), labels[train].to(device))
        del raw, h
        erased, leace = forward(model, docs, readout, erasers)
        for i, layer in enumerate(readout):
            probes.append(dict(condition=condition, mode="leace", layer=layer,
                               **fit_probe(erased[:, i], labels, split, device)))
        del erased
        scores = pd.DataFrame([dict(case_id=cases[i]["case_id"], value=cases[i]["value"],
                                    result=cases[i]["result"]) for i in test])
        scores["baseline"], scores["leace"] = baseline, leace
        random_columns = []
        for seed in range(42, 47):
            edits = {}
            for layer, (mean, left, _) in erasers.items():
                noise = torch.randn(left.shape, generator=torch.Generator().manual_seed(seed))
                basis = torch.linalg.qr(noise, mode="reduced").Q.to(mean)
                edits[layer] = mean, basis, basis
            _, hits = forward(model, [docs[i] for i in test], [], edits)
            name = f"random_{seed}"
            scores[name] = hits
            random_columns.append(name)
        scores["random"] = scores[random_columns].mean(axis=1)
        scores.to_csv(output / f"{condition}_cases.csv", index=False)
        rates = 100 * scores[["baseline", "random", "leace"]].mean()
        behavior.append(dict(condition=condition, n=len(test), baseline_pct=rates.baseline,
                             random_pct=rates.random, leace_pct=rates.leace,
                             random_minus_leace_pp=rates.random - rates.leace))
    table = pd.DataFrame(probes)
    table.to_csv(output / "probe_layers.csv", index=False)
    # Compare before/after using the same candidate layers, independently selected on val.
    matched = table[table.layer.isin(readout)]
    best = matched.groupby(["condition", "mode"]).validation_ce.idxmin()
    matched.loc[best].to_csv(output / "probe_matched.csv", index=False)
    best = table.groupby(["condition", "mode"]).validation_ce.idxmin()
    table.loc[best].to_csv(output / "probe_selected.csv", index=False)
    pd.DataFrame(behavior).to_csv(output / "behavior.csv", index=False)
    write_json(output / "settings.json", dict(data=str(data), checkpoint=str(checkpoint), lr=.001,
               epochs=300, validation_interval=10, l2=.0001, batch_size=2048, seed=42,
               readout_layers=readout, intervention_layers=layers, random_seeds=list(range(42, 47))))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("data", "checkpoint", "output"):
        parser.add_argument(arg, type=Path)
    parser.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    args = parser.parse_args()
    run(args.data, args.checkpoint, args.output, args.device)
