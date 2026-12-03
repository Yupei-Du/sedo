"""Import fixed questions, cache full tokens/masks, then select a finite budget."""

import argparse
import gzip
from pathlib import Path

import numpy as np

from .config import TASKS as SETTINGS, METHODS, PAPER_BINS
from .masks import step_masks, token_masks, probability_name, training_mask_path
from .store import (
    records,
    write_records,
    open_arrow,
    write_arrow,
    write_selected_arrow,
    read_json,
    write_json,
    seed_for,
)
from .tasks import TASKS
from .tokenize import encode_record, features, mask_features
from .views import view_length


def source_rows(path):
    path = Path(path)
    if path.is_dir() and (path / "state.json").exists():
        from datasets import load_from_disk

        yield from load_from_disk(str(path))
    elif path.name == "manifest.json":
        manifest = read_json(path)
        for item in manifest.get("shards", manifest.get("bins", [])):
            file = item["path"] if isinstance(item, dict) else item
            file = Path(file)
            yield from source_rows(file if file.is_absolute() else path.parent / file)
    else:
        yield from records(path)


def import_sources(task, sources, output, limit=None, train=False):
    seen = set()

    def converted():
        count = 0
        for source in sources:
            for old in source_rows(source):
                row = (
                    old
                    if "problem" in old and "steps" in old
                    else TASKS[task].convert(old)
                )
                if row["id"] in seen:
                    continue
                seen.add(row["id"])
                low, high = (
                    SETTINGS[task]["train_range"]
                    if train
                    else [PAPER_BINS[task][0][0], PAPER_BINS[task][-1][1]]
                )
                if not low <= row["horizon"] < high:
                    continue
                yield row
                count += 1
                if limit is not None and count >= limit:
                    return

    write_records(output, converted())


def tokenizer_metadata(tokenizer):
    """Compute tokenizer identity once, shared by all preparation workers."""
    native_prefix = tokenizer("", add_special_tokens=True)["input_ids"]
    identity = (
        tokenizer.backend_tokenizer.to_str(),
        tokenizer.bos_token_id,
        tokenizer.eos_token_id,
        tokenizer.pad_token_id,
        native_prefix,
    )
    return dict(
        tokenizer=tokenizer.name_or_path,
        tokenizer_fingerprint=str(seed_for(identity)),
        bos_id=tokenizer.bos_token_id,
        eos_id=tokenizer.eos_token_id,
        pad_id=tokenizer.pad_token_id,
        add_bos=bool(native_prefix),
        step_separator="newline_in_step",
        seed=42,
    )


def build_tokens(
    root,
    task,
    tokenizer_key,
    tokenizer,
    *,
    staging=False,
    metadata=None,
    save_tokenizer=True,
):
    root = Path(root)
    source = root / ("staging" if staging else "data") / task / "train.jsonl.gz"
    if not source.is_file():
        raise FileNotFoundError(source)
    target = root / "cache" / task / "tokens" / tokenizer_key
    filename = "records.arrow" if staging else "selected.arrow"
    metadata = tokenizer_metadata(tokenizer) if metadata is None else metadata
    existing = target / "metadata.json"
    if existing.is_file() and (target / filename).is_file():
        # Existing masks and packing orders refer to this tokenization.
        if metadata["tokenizer_fingerprint"] != read_json(existing)["tokenizer_fingerprint"]:
            raise ValueError(f"{tokenizer_key}: tokenizer differs from the existing token cache; use a fresh data root")
    if staging and save_tokenizer:
        tokenizer.save_pretrained(root / "data" / "tokenizers" / tokenizer_key)
    if staging:
        (root / "cache" / task / "lengths.npz").unlink(missing_ok=True)
    write_arrow(
        target / filename,
        (encode_record(r, tokenizer, TASKS[task].render) for r in records(source)),
        features(),
    )
    if save_tokenizer:
        tokenizer.save_pretrained(target / "tokenizer")
    write_json(target / "metadata.json", metadata)
    build_token_masks(root, task, tokenizer_key, staging=staging)


def build_token_masks(root, task, tokenizer_key, *, probability=0.3, staging=False):
    root = Path(root)
    name = probability_name(probability)
    cache = root / "cache" / task
    suffix = ".arrow" if staging else ".selected.arrow"
    mask_path = cache / "masks" / "token" / tokenizer_key / f"{name}_s42{suffix}"
    if mask_path.exists():
        return
    token_folder = cache / "tokens" / tokenizer_key
    token_path = token_folder / ("records.arrow" if staging else "selected.arrow")
    token_rows = open_arrow(token_path).select_columns(["id", "eligible"])
    metadata = read_json(token_folder / "metadata.json")
    if staging and probability == 0.3:
        (cache / "lengths.npz").unlink(missing_ok=True)
    write_arrow(
        mask_path,
        (
            dict(
                id=row["id"],
                masks=token_masks(
                    row["id"],
                    row["eligible"],
                    metadata["tokenizer_fingerprint"],
                    probability,
                ),
            )
            for row in token_rows
        ),
        mask_features(),
    )


def build_step_masks(root, task, *, probability=0.3, staging=False):
    root = Path(root)
    name = probability_name(probability)
    source = root / ("staging" if staging else "data") / task / "train.jsonl.gz"
    suffix = ".arrow" if staging else ".selected.arrow"
    for group in (1, 2, 4):
        # use seed 42 to generate masks for different probabilities
        mask_path = (
            root
            / "cache"
            / task
            / "masks"
            / "step"
            / f"group{group}_{name}_s42{suffix}"
        )
        if mask_path.exists():
            continue
        if staging and probability == 0.3:
            (root / "cache" / task / "lengths.npz").unlink(missing_ok=True)
        write_arrow(
            mask_path,
            (
                dict(
                    id=row["id"],
                    masks=step_masks(row["id"], len(row["steps"]), group, probability),
                )
                for row in records(source)
            ),
            mask_features(),
        )


def pack_count(lengths, capacity):
    packs, used = 0, 0
    for length in lengths:
        if length > capacity:
            raise ValueError("oversized view passed the common filter")
        if used and used + length > capacity:
            packs += 1
            used = 0
        used += int(length)
    return packs + int(used > 0)


def slot_order(base_count, views, task, segment=0):
    rng = np.random.default_rng(seed_for(42, "order", task, views, segment))
    return rng.permutation(base_count * views).astype(np.int64)


def compute_lengths(root, task, *, save=True):
    """Read compact columns once; return per-view lengths and the common size filter."""
    root = Path(root)
    cache = root / "cache" / task
    steps = {
        group: open_arrow(cache / "masks" / "step" / f"group{group}_p03_s42.arrow")
        for group in (1, 2, 4)
    }
    n = len(steps[1])
    if any(len(ds) != n for ds in steps.values()):
        raise ValueError("step-mask row counts differ")
    columns = ["id", "length", "step_spans"]
    lengths, within_capacity = {}, np.ones(n, dtype=bool)
    capacity = SETTINGS[task]["capacity"]
    for key in ("qwen", "gemma"):
        rows = open_arrow(cache / "tokens" / key / "records.arrow").select_columns(
            columns
        )
        masks = open_arrow(cache / "masks" / "token" / key / "p03_s42.arrow")
        if len(rows) != n or len(masks) != n:
            raise ValueError("cache row counts differ")
        arrays = {"full": np.zeros(n, dtype=np.int32)}
        for method in (
            "token_drop",
            "mft",
            "sedo",
            "sedo_r",
            "sedo/g2",
            "sedo_r/g2",
            "sedo/g4",
            "sedo_r/g4",
        ):
            arrays[method] = np.zeros((n, 4), dtype=np.int32)
        # Iterators decode only the projected columns, never full token arrays.
        aligned = zip(rows, masks, steps[1], steps[2], steps[4], strict=True)
        for i, (row, tm, g1, g2, g4) in enumerate(aligned):
            if any(x["id"] != row["id"] for x in (tm, g1, g2, g4)):
                raise ValueError("token cache and masks have different source IDs")
            length = row["length"]
            arrays["full"][i] = length
            arrays["mft"][i] = length
            arrays["token_drop"][i] = [length - len(mask) for mask in tm["masks"]]
            within_capacity[i] &= length <= capacity
            for group, choices in ((1, g1), (2, g2), (4, g4)):
                suffix = "" if group == 1 else f"/g{group}"
                for view, chosen in enumerate(choices["masks"]):
                    arrays["sedo" + suffix][i, view] = view_length(row, "sedo", chosen)
                    expanded = length + len(chosen)
                    arrays["sedo_r" + suffix][i, view] = expanded
                    within_capacity[i] &= expanded <= capacity
        lengths[key] = arrays
    if save:
        flat = {
            f"{key}/{method}": values
            for key, arrays in lengths.items()
            for method, values in arrays.items()
        }
        np.savez(cache / "lengths.npz", within_capacity=within_capacity, **flat)
    return lengths, within_capacity


def gsm_balanced_families(by_stratum):
    """Every block has one source per H/template in each of the five roles."""
    templates = ("crazy_zootopia", "teachers_in_school", "movie_festival_awards")
    strata = [f"{h}/{template}" for h in range(16, 26) for template in templates]
    counts = {name: len(by_stratum.get(name, [])) for name in strata}
    blocks = min(counts.values()) // 5
    if not blocks:
        raise ValueError(
            f"balanced GSM needs at least five sources per stratum: {counts}"
        )
    pools = {}
    for name in strata:
        rows = np.array(by_stratum[name], dtype=np.int64)
        np.random.default_rng(seed_for(42, "select", "gsm", name)).shuffle(rows)
        pools[name] = rows
    families = np.empty((blocks * len(strata), 5), dtype=np.int64)
    for role in range(5):
        rng = np.random.default_rng(seed_for(42, "gsm", "family_role", role))
        order = rng.permutation(len(strata))
        for offset, stratum_index in enumerate(order):
            source_rows = pools[strata[stratum_index]][role : blocks * 5 : 5]
            families[offset :: len(strata), role] = source_rows
    return families, counts


def select(root, task, views_steps=None):
    """One common base/fresh pool. Simulate lengths only; never store packs."""
    root = Path(root)
    cache = root / "cache" / task
    views_steps = views_steps or {4: 40000, 8: 80000}
    tokens = {
        k: open_arrow(cache / "tokens" / k / "records.arrow") for k in ("qwen", "gemma")
    }
    steps = {
        g: open_arrow(cache / "masks" / "step" / f"group{g}_p03_s42.arrow")
        for g in (1, 2, 4)
    }
    tm = {
        k: open_arrow(cache / "masks" / "token" / k / "p03_s42.arrow") for k in tokens
    }
    n = len(tokens["qwen"])
    capacity = SETTINGS[task]["capacity"]
    if any(len(ds) != n for ds in [*tokens.values(), *steps.values(), *tm.values()]):
        raise ValueError("cache row counts differ")
    length_cache = cache / "lengths.npz"
    if length_cache.exists():
        with np.load(length_cache) as saved:
            within_capacity = saved["within_capacity"]
            lengths = {key: {} for key in tokens}
            for name in saved.files:
                if name != "within_capacity":
                    key, method = name.split("/", 1)
                    lengths[key][method] = saved[name]
        wrong_length = any(
            len(a) != n for values in lengths.values() for a in values.values()
        )
        if len(within_capacity) != n or wrong_length:
            raise ValueError("length cache row count differs")
    else:
        lengths, within_capacity = compute_lengths(root, task)
    heldout, heldout_keys = set(), set()
    for split in ("validation", "test"):
        for row in records(root / "data" / task / f"{split}.jsonl.gz"):
            if row["id"] in heldout or TASKS[task].identity(row) in heldout_keys:
                raise ValueError("duplicate/overlapping validation and test IDs")
            heldout.add(row["id"])
            heldout_keys.add(TASKS[task].identity(row))
    policy_path = root / "data" / task / "selection_policy.json"
    balanced = policy_path.exists() and read_json(policy_path).get(
        "balance_h_template", False
    )
    if balanced and task != "gsm":
        raise ValueError("H/template balancing is defined only for GSM")
    eligible, ids, seen_keys, by_stratum = [], [], set(), {}
    index = root / "staging" / task / "index.jsonl.gz"
    raw_source = root / "staging" / task / "train.jsonl.gz"
    indexed = index.exists()
    source_ids = tokens["qwen"].select_columns(["id"])
    aligned = zip(records(index if indexed else raw_source), source_ids, strict=True)
    for i, (raw, token_id) in enumerate(aligned):
        identity = raw["id"]
        if identity != token_id["id"]:
            raise ValueError("source index and token cache IDs differ")
        ids.append(identity)
        key = raw["key"] if indexed else TASKS[task].identity(raw)
        ok = (
            identity not in heldout and key not in heldout_keys and key not in seen_keys
        )
        seen_keys.add(key)
        low, high = SETTINGS[task]["train_range"]
        ok &= low <= raw["horizon"] < high and within_capacity[i]
        if ok:
            eligible.append(i)
            if balanced:
                stratum = (
                    raw["stratum"]
                    if indexed
                    else f'{int(raw["horizon"])}/{raw["problem"]["template"]}'
                )
                by_stratum.setdefault(stratum, []).append(i)
    if len(ids) != n:
        raise ValueError("raw source count changed")
    if balanced:
        families, stratum_counts = gsm_balanced_families(by_stratum)
        family_unit = 30
    else:
        pool = np.array(eligible, dtype=np.int64)
        np.random.default_rng(seed_for(42, "select", task)).shuffle(pool)
        families = pool[: len(pool) // 5 * 5].reshape(-1, 5)
        family_unit, stratum_counts = 1, {}
    if not len(families):
        raise ValueError("no five-source families survived filtering")
    shortage_details = f"; eligible_by_stratum={stratum_counts}" if balanced else ""

    def round_families(count):
        return ((count + family_unit - 1) // family_unit) * family_unit

    def counts(family_rows, order, views):
        base, fresh = family_rows[:, 0], family_rows[:, 1:]
        b, slot = np.divmod(order, views)
        partial = slot - views // 2
        p = np.maximum(partial, 0)
        result = {}
        for key, arrays in lengths.items():
            # Use the same base questions across objectives and step-group sizes.
            for method in (*METHODS, "sedo_r", "sedo/g2", "sedo_r/g2", "sedo/g4", "sedo_r/g4"):
                values = arrays["full"][base[b]].copy()
                if method == "fresh_full":
                    select_partial = partial >= 0
                    values[select_partial] = arrays["full"][
                        fresh[b[select_partial], p[select_partial]]
                    ]
                elif method != "full":
                    select_partial = partial >= 0
                    values[select_partial] = arrays[method][
                        base[b[select_partial]], p[select_partial]
                    ]
                result[f"{key}/{method}"] = pack_count(values, capacity)
        return result

    # Grow a deterministic common prefix; never tune N separately per method.
    base_count = min(round_families(1024), len(families))
    target = views_steps[4] * SETTINGS[task]["global_batch"]
    while True:
        order4 = slot_order(base_count, 4, task)
        counts4 = counts(families[:base_count], order4, 4)
        minimum = min(counts4.values())
        if minimum >= target:
            break
        if base_count == len(families):
            raise ValueError(
                f"candidate pool insufficient: {minimum} packs, need {target}; add structured sources{shortage_details}"
            )
        base_count = min(
            len(families),
            round_families(
                max(base_count + 1, int(base_count * target / max(1, minimum) * 1.01))
            ),
        )
    # V8 first uses the same base IDs. Tail additions cannot reorder that prefix.
    initial_count = base_count
    order8 = slot_order(base_count, 8, task)
    target8 = views_steps[8] * SETTINGS[task]["global_batch"]
    segment = 1
    order_segments = {4: [initial_count], 8: [initial_count]}
    while True:
        counts8 = counts(families[:base_count], order8, 8)
        minimum = min(counts8.values())
        if minimum >= target8:
            break
        if base_count == len(families):
            raise ValueError(
                f"v8 candidate pool insufficient: {minimum} packs, need {target8}{shortage_details}"
            )
        extra = min(
            len(families) - base_count,
            round_families(
                max(1, int(base_count * (target8 / minimum - 1) * 1.05) + 1)
            ),
        )
        tail = slot_order(extra, 8, task, segment) + base_count * 8
        order8 = np.concatenate([order8, tail])
        base_count += extra
        segment += 1
        order_segments[8].append(extra)
    chosen = families[:base_count]
    selected_set = set(chosen.ravel().tolist())
    destination = root / "data" / task
    # Staging has exactly one canonical record per line. Copy selected lines
    # directly; decoding and serializing every teacher trace is unnecessary.
    temporary = destination / "train.jsonl.tmp"
    with gzip.open(raw_source, "rb") as source, gzip.open(
        temporary, "wb", compresslevel=1
    ) as target:
        for i, line in enumerate(source):
            if i in selected_set:
                target.write(line)
    temporary.replace(destination / "train.jsonl.gz")
    # Compact all caches to exactly the public train order, keeping stable IDs.
    old_rows = sorted(selected_set)
    new_row = {old: new for new, old in enumerate(old_rows)}
    for key, ds in tokens.items():
        write_selected_arrow(cache / "tokens" / key / "selected.arrow", ds, old_rows)
    for kind, pools in [("step", steps), ("token", tm)]:
        for key, ds in pools.items():
            out = (
                cache
                / "masks"
                / kind
                / (
                    f"group{key}_p03_s42.selected.arrow"
                    if kind == "step"
                    else f"{key}/p03_s42.selected.arrow"
                )
            )
            write_selected_arrow(out, ds, old_rows)
    selection = dict(
        base_rows=[new_row[int(x)] for x in chosen[:, 0]],
        fresh_rows=[[new_row[int(x)] for x in row] for row in chosen[:, 1:]],
        base_ids=[ids[int(x)] for x in chosen[:, 0]],
        fresh_ids=[[ids[int(x)] for x in row] for row in chosen[:, 1:]],
        balance_h_template=bool(balanced),
        eligible_by_stratum=stratum_counts,
        four_view_base_count=initial_count,
        eight_view_supplement_count=base_count - initial_count,
        counts={"4": counts4, "8": counts8},
        seed=42,
        cache_file="selected.arrow",
        order_segments=order_segments,
    )
    write_json(destination / "selection.json", selection)
    for v, order in [(4, order4), (8, order8)]:
        folder = cache / "orders" / f"v{v}"
        folder.mkdir(parents=True, exist_ok=True)
        np.save(folder / "order.npy", order)
    write_json(
        destination / "metadata.json",
        dict(
            task=task,
            records=len(old_rows),
            candidate_records=n,
            eligible_records=len(eligible),
            views_steps=views_steps,
            bins=PAPER_BINS[task],
            newline_protection=False,
            seed=42,
            tokenizers={
                k: read_json(cache / "tokens" / k / "metadata.json") for k in tokens
            },
        ),
    )
    return selection


def base_question_count(selection, views):
    if views == 4 and "four_view_base_count" in selection:
        return selection["four_view_base_count"]
    segments = selection.get("order_segments", {}).get(str(views))
    return sum(segments) if segments else len(selection["base_rows"])


def rebuild_orders(root, task):
    """Use published family IDs and segment counts; do not select new families."""
    root = Path(root)
    selection = read_json(root / "data" / task / "selection.json")
    if "base_ids" in selection:
        ids = [r["id"] for r in records(root / "data" / task / "train.jsonl.gz")]
        if [ids[i] for i in selection["base_rows"]] != selection["base_ids"]:
            raise ValueError("public train order differs from selection.json")
        if [[ids[i] for i in row] for row in selection["fresh_rows"]] != selection["fresh_ids"]:
            raise ValueError("public replacement rows differ from selection.json")
    for views in (4, 8):
        offset, parts = 0, []
        count = base_question_count(selection, views)
        segments = selection.get("order_segments", {}).get(str(views), [count])
        for segment, count in enumerate(segments):
            parts.append(slot_order(count, views, task, segment) + offset * views)
            offset += count
        folder = root / "cache" / task / "orders" / f"v{views}"
        folder.mkdir(parents=True, exist_ok=True)
        np.save(folder / "order.npy", np.concatenate(parts))


def run_slot_lengths(config):
    """Lengths of the fixed slots, cached independently of the training seed."""
    root = Path(config["data_root"])
    task, key, method = config["task"], config["tokenizer_key"], config["method"]
    views, group = config["views"], config["step_group_size"]
    cache = root / "cache" / task
    probability = config["probability"]
    mask_path = training_mask_path(root, task, method, key, group, probability)
    mask_suffix = f"_{probability_name(probability)}_s42" if mask_path else ""
    path = cache / "lengths" / key / f"{method}_v{views}_g{group}{mask_suffix}.npy"
    if path.exists():
        return np.load(path, mmap_mode="r")
    selection = read_json(root / "data" / task / "selection.json")
    count = base_question_count(selection, views)
    base = np.asarray(selection["base_rows"][:count])
    rows = open_arrow(cache / "tokens" / key / "selected.arrow").select_columns(
        ["length", "step_spans"]
    )
    full = np.asarray(rows["length"], dtype=np.int32)
    lengths = np.repeat(full[base, None], views, axis=1)
    if method == "fresh_full":
        if not selection["fresh_rows"]:
            raise ValueError("Fresh-Full needs a training split generated with --with-fresh")
        fresh = np.asarray(selection["fresh_rows"][:count])
        lengths[:, views // 2 :] = full[fresh[:, : views // 2]]
    elif method not in ("full", "mft"):
        masks = open_arrow(mask_path)
        for i, row in enumerate(base):
            choices = masks[int(row)]["masks"][: views // 2]
            source = rows[int(row)] if method == "sedo" else {"length": int(full[row])}
            lengths[i, views // 2 :] = [
                view_length(source, method, mask) for mask in choices
            ]
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, lengths.reshape(-1))
    return lengths.reshape(-1)


def budget_order(lengths, capacity, target_packs, seed):
    """Shuffle every slot once before reuse; stop at the final complete pack."""
    if not len(lengths) or np.min(lengths) <= 0 or np.max(lengths) > capacity:
        raise ValueError("view lengths must be positive and fit in one pack")
    if target_packs <= 0:
        raise ValueError("target_packs must be positive")
    rng = np.random.default_rng(seed)
    order, used, completed = [], 0, 0
    while True:
        for slot in rng.permutation(len(lengths)):
            length = int(lengths[slot])
            if used and used + length > capacity:
                completed += 1
                if completed == target_packs:
                    return np.asarray(order, dtype=np.int64)
                used = 0
            order.append(int(slot))
            used += length


def prepare_run_order(config):
    """Prepare once at startup; reuse the saved order on restart."""
    training_mask_path(
        config["data_root"],
        config["task"],
        config["method"],
        config["tokenizer_key"],
        config["step_group_size"],
        config["probability"],
    )
    path = Path(config.get("order_path", Path(config["output_dir"]) / "order.npy"))
    if path.exists():
        return path
    view_lengths = run_slot_lengths(config)
    oversized = np.flatnonzero(view_lengths > config["capacity"])
    if len(oversized):
        view_index = int(oversized[0])
        base_index, view_slot = divmod(view_index, config["views"])
        root = Path(config["data_root"])
        selection = read_json(root / "data" / config["task"] / "selection.json")
        row = selection["base_rows"][base_index]
        partial = view_slot - config["views"] // 2
        if config["method"] == "fresh_full" and partial >= 0:
            row = selection["fresh_rows"][base_index][partial]
        token_path = (
            root
            / "cache"
            / config["task"]
            / "tokens"
            / config["tokenizer_key"]
            / "selected.arrow"
        )
        question_id = open_arrow(token_path).select_columns(["id"])[row]["id"]
        raise ValueError(
            f"Oversized view: question={question_id}, view={view_slot}, "
            f"method={config['method']}, probability={config['probability']}, "
            f"group={config['step_group_size']}, length={view_lengths[view_index]}, "
            f"capacity={config['capacity']}"
        )
    order = budget_order(
        view_lengths,
        config["capacity"],
        config["max_steps"] * config["global_batch"],
        config["seed"],
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp.npy")
    np.save(temporary, order)
    temporary.replace(path)
    return path


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--task", choices=TASKS, required=True)
    sub = p.add_subparsers(dest="stage", required=True)
    imp = sub.add_parser("import")
    imp.add_argument("--sources", nargs="+", required=True)
    imp.add_argument("--split", choices=["train", "validation", "test"], required=True)
    imp.add_argument("--limit", type=int)
    tok = sub.add_parser("tokens")
    tok.add_argument("--tokenizer", required=True)
    tok.add_argument("--key", choices=["qwen", "gemma"], required=True)
    tok.add_argument(
        "--staging",
        action="store_true",
        help="use candidate data instead of selected data",
    )
    mask = sub.add_parser("masks")
    mask.add_argument(
        "--staging",
        action="store_true",
        help="use candidate data instead of selected data",
    )
    mask.add_argument("--probability", type=float, default=0.3)
    sub.add_parser("orders")
    run_order = sub.add_parser("run-order")
    run_order.add_argument("--config", type=Path, required=True)
    sub.add_parser("select")
    args = p.parse_args()
    if args.stage == "import":
        out = (
            args.root
            / ("staging" if args.split == "train" else "data")
            / args.task
            / f"{args.split}.jsonl.gz"
        )
        import_sources(args.task, args.sources, out, args.limit, args.split == "train")
    elif args.stage == "tokens":
        from transformers import AutoTokenizer

        build_tokens(
            args.root,
            args.task,
            args.key,
            AutoTokenizer.from_pretrained(args.tokenizer),
            staging=args.staging,
        )
    elif args.stage == "masks":
        build_step_masks(
            args.root, args.task, probability=args.probability, staging=args.staging
        )
        for key in ("qwen", "gemma"):
            if not (args.root / "cache" / args.task / "tokens" / key).is_dir():
                continue
            build_token_masks(
                args.root,
                args.task,
                key,
                probability=args.probability,
                staging=args.staging,
            )
    elif args.stage == "run-order":
        print(prepare_run_order(read_json(args.config)))
    elif args.stage == "orders":
        rebuild_orders(args.root, args.task)
    elif args.stage == "select":
        select(args.root, args.task)


if __name__ == "__main__":
    main()
