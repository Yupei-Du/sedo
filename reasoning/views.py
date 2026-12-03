"""Slice-based span replacement, full branches, and whole-document packing."""

from dataclasses import dataclass, fields, replace

import torch


@dataclass
class Pack:
    input_ids: torch.Tensor
    position_ids: torch.Tensor
    predict_at: torch.Tensor
    targets: torch.Tensor
    # One entry per main sequence / appended span, not per token.
    segment_ends: torch.Tensor
    document_starts: torch.Tensor
    prefix_ends: torch.Tensor
    branch_starts: torch.Tensor
    pack_end: int  # Exclusive end of content; trailing padding starts here.
    num_documents: int

    def to(self, device):
        return Pack(
            **{
                f.name: (
                    getattr(self, f.name).to(device)
                    if isinstance(getattr(self, f.name), torch.Tensor)
                    else getattr(self, f.name)
                )
                for f in fields(self)
            }
        )


def _branch_document(ids, prompt_length, spans, mask_id):
    """One PAD per selected step; each original target is predicted once."""
    tokens = torch.as_tensor(ids, dtype=torch.long)
    spans = torch.as_tensor(spans, dtype=torch.long).reshape(-1, 2)
    starts, ends = spans.unbind(1)
    lengths = ends - starts
    if len(spans):
        if (
            (starts < prompt_length).any()
            or (ends > len(tokens)).any()
            or (lengths <= 0).any()
        ):
            raise ValueError("masked steps must lie inside the target sequence")
        if (starts[1:] < ends[:-1]).any():
            raise ValueError("step spans must be sorted and nonoverlapping")

    removed = lengths - 1
    prefix_ends = starts - (removed.cumsum(0) - removed)
    main_length = len(tokens) - int(removed.sum())
    branch_starts = main_length + lengths.cumsum(0) - lengths
    main_parts, branch_parts, branch_positions = [], [], []
    predictor = torch.full_like(tokens, -1)
    cursor = 0
    for (a, b), p, branch in zip(
        spans.tolist(), prefix_ends.tolist(), branch_starts.tolist()
    ):
        main_parts.extend([tokens[cursor:a], tokens.new_tensor([mask_id])])
        predictor[cursor:a] = torch.arange(p - (a - cursor), p) - 1
        # The preceding main token predicts the first missing token. The branch
        # then predicts its own remaining tokens, never the next main step.
        predictor[a] = p - 1
        predictor[a + 1 : b] = torch.arange(branch, branch + b - a - 1)
        branch_parts.append(tokens[a:b])
        branch_positions.append(torch.arange(p, p + b - a))
        cursor = b
    main_parts.append(tokens[cursor:])
    predictor[cursor:] = (
        torch.arange(main_length - (len(tokens) - cursor), main_length) - 1
    )

    input_ids = torch.cat(main_parts + branch_parts)
    segment_ends = torch.cat([torch.tensor([main_length]), branch_starts + lengths])
    return Pack(
        input_ids=input_ids,
        position_ids=torch.cat([torch.arange(main_length), *branch_positions]),
        predict_at=predictor[prompt_length:],
        targets=tokens[prompt_length:],
        segment_ends=segment_ends,
        document_starts=torch.zeros_like(segment_ends),
        prefix_ends=torch.cat([torch.tensor([0]), prefix_ends]),
        branch_starts=torch.cat([torch.tensor([0]), branch_starts]),
        pack_end=len(input_ids),
        num_documents=1,
    )


def combine_documents(documents, capacity, pad_id, pad_to_capacity=True):
    """Each document occupies [main | branches]; only the pack tail is padded."""
    used = sum(len(d.input_ids) for d in documents)
    if not documents or used > capacity:
        raise ValueError("pack must contain whole documents within capacity")
    offsets = [0]
    for document in documents[:-1]:
        offsets.append(offsets[-1] + len(document.input_ids))
    values = {}
    shifted = {
        "predict_at",
        "segment_ends",
        "document_starts",
        "prefix_ends",
        "branch_starts",
    }
    for name in (
        "input_ids",
        "position_ids",
        "predict_at",
        "targets",
        *sorted(shifted - {"predict_at"}),
    ):
        values[name] = torch.cat(
            [
                getattr(d, name) + (offset if name in shifted else 0)
                for d, offset in zip(documents, offsets)
            ]
        )
    if pad_to_capacity:
        values["input_ids"] = torch.cat(
            [values["input_ids"], torch.full((capacity - used,), pad_id)]
        )
        values["position_ids"] = torch.cat(
            [values["position_ids"], torch.zeros(capacity - used, dtype=torch.long)]
        )
    return Pack(
        **values,
        pack_end=used,
        num_documents=sum(d.num_documents for d in documents)
    )


def collate_packs(packs, pad_id):
    """Flatten variable-length packs into [1, total_tokens], like padding-free SFT.

    If fixed-size packing was requested, move all padding to the batch tail.
    Each original document keeps its own boundaries and logical positions.
    """
    capacity = sum(len(p.input_ids) for p in packs)
    trimmed = [
        replace(
            p,
            input_ids=p.input_ids[: p.pack_end],
            position_ids=p.position_ids[: p.pack_end],
        )
        for p in packs
    ]
    return combine_documents(trimmed, capacity, pad_id, pad_to_capacity=True)


def make_view(row, method, selected, mask_id):
    """All offsets refer to the one immutable full-token record."""
    ids = list(row["input_ids"])
    if method in ("token_drop", "sedo"):
        removed = (
            set(selected)
            if method == "token_drop"
            else {i for step in selected for i in range(*row["step_spans"][step])}
        )
        ids = [v for i, v in enumerate(ids) if i not in removed]
    spans = [row["step_spans"][i] for i in selected] if method == "sedo_r" else []
    doc = _branch_document(ids, row["prompt_length"], spans, mask_id)
    if method == "mft":
        doc.input_ids[selected] = mask_id
    return doc


def view_length(row, method, selected):
    length = row["length"]
    if method == "token_drop":
        return length - len(selected)
    if method == "sedo":
        return length - sum(
            row["step_spans"][i][1] - row["step_spans"][i][0] for i in selected
        )
    if method == "sedo_r":
        return length + len(selected)
    return length
