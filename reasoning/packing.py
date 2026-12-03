"""Next-fit packing with an explicit first-unconsumed-slot cursor."""

from dataclasses import dataclass
import numpy as np
from .store import open_arrow, read_json
from .masks import training_mask_path
from .views import make_view, view_length, combine_documents


@dataclass
class Reference:
    row: int
    partial: int  # -1 for full
    length: int


class ViewStore:
    def __init__(
        self,
        root,
        task,
        tokenizer_key,
        method,
        views,
        group=1,
        order_path=None,
        *,
        probability=0.3,
    ):
        from pathlib import Path

        root = Path(root)
        base = root / "cache" / task
        self.rows = open_arrow(base / "tokens" / tokenizer_key / "selected.arrow")
        mask_path = training_mask_path(
            root, task, method, tokenizer_key, group, probability
        )
        self.masks = open_arrow(mask_path) if mask_path else None
        self.probability, self.group = probability, group
        self.metadata = read_json(base / "tokens" / tokenizer_key / "metadata.json")
        self.order = np.load(
            order_path or base / "orders" / f"v{views}" / "order.npy", mmap_mode="r"
        )
        self.selection = read_json(root / "data" / task / "selection.json")
        self.base_rows = self.selection["base_rows"]
        self.fresh_rows = self.selection["fresh_rows"]
        self.method, self.views = method, views
        self.lengths = np.array(self.rows["length"], dtype=np.int32)

    def __len__(self):
        return len(self.order)

    def reference(self, cursor):
        base, slot = divmod(int(self.order[cursor]), self.views)
        row = self.base_rows[base]
        partial = slot - self.views // 2
        if self.method == "fresh_full" and partial >= 0:
            row, partial = self.fresh_rows[base][partial], -1
        elif self.method == "full":
            partial = -1
        selected = self.masks[row]["masks"][partial] if partial >= 0 else []
        source = {"length": int(self.lengths[row])}
        if self.method == "sedo" and selected:
            source["step_spans"] = self.rows[row]["step_spans"]
        length = view_length(source, self.method, selected)
        return Reference(row, partial, length)

    def document(self, ref):
        selected = self.masks[ref.row]["masks"][ref.partial] if ref.partial >= 0 else []
        doc = make_view(
            self.rows[ref.row], self.method, selected, self.metadata["pad_id"]
        )
        if len(doc.input_ids) != ref.length:
            raise ValueError("prepared length and materialized view disagree")
        return doc

    def assemble(self, references):
        docs = [self.document(r) for r in references]
        return combine_documents(
            docs,
            sum(len(doc.input_ids) for doc in docs),
            self.metadata["pad_id"],
            False,
        )


def next_pack(store, cursor, capacity):
    refs, used = [], 0
    while cursor < len(store):
        ref = store.reference(cursor)
        if ref.length > capacity:
            raise ValueError(
                f"Oversized view: question={store.rows[ref.row]['id']}, "
                f"view={int(store.order[cursor]) % store.views}, method={store.method}, "
                f"probability={store.probability}, group={store.group}, "
                f"length={ref.length}, capacity={capacity}"
            )
        if refs and used + ref.length > capacity:
            break  # This reference was inspected, NOT consumed.
        refs.append(ref)
        used += ref.length
        cursor += 1
    if not refs:
        raise StopIteration(
            "prepared views exhausted; prepare enough data for the fixed budget"
        )
    return refs, cursor


def next_update(store, cursor, capacity, global_batch):
    packs = []
    for _ in range(global_batch):
        refs, cursor = next_pack(store, cursor, capacity)
        packs.append(refs)
    return packs, cursor
