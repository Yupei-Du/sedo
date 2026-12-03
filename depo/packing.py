from typing import Callable, Dict, List

import torch
from torch.utils.data import DataLoader, Dataset

from .data_utils import get_dist_info


MAX_SAMPLES_PER_BLOCK = 64
META_FIELD_PREFIX = 'meta_'


def _meta_field_names(sample: dict) -> list[str]:
    return sorted(key for key in sample if str(key).startswith(META_FIELD_PREFIX))


class PackedStatelessDataset(Dataset):
    '''Packed map-style dataset over the absolute block-ordinal interval [start, end).'''

    def __init__(
        self,
        make_example_fn: Callable[[int], dict],
        start_block_ordinal: int = 0,
        end_block_ordinal: int = 0,
        block_size: int = 2048,
        heldout_keys: set[str] | None = None,
        sample_key_field: str | None = None,
    ):
        self.make_example_fn = make_example_fn
        self.start_block_ordinal = int(start_block_ordinal)
        self.end_block_ordinal = int(end_block_ordinal)
        self.block_size = int(block_size)
        self.heldout_keys = heldout_keys
        self.sample_key_field = sample_key_field
        rank, world_size = get_dist_info()
        self.rank = int(rank)
        self.world_size = int(world_size)

    def _source_index(self, block_ordinal: int, local_idx: int) -> int:
        return (block_ordinal * MAX_SAMPLES_PER_BLOCK + local_idx) * self.world_size + self.rank

    def _generate_block(self, block_ordinal: int) -> dict:
        block_ids = []
        block_labels = None
        block_meta = None
        local_idx = 0

        while len(block_ids) < self.block_size:
            assert local_idx < MAX_SAMPLES_PER_BLOCK, (
                f'block consumed >= {MAX_SAMPLES_PER_BLOCK} samples'
            )
            source_index = self._source_index(block_ordinal, local_idx)
            make_for_block = getattr(self.make_example_fn, 'make_for_block', None)
            if callable(make_for_block):
                sample = make_for_block(source_index, block_ordinal)
            else:
                sample = self.make_example_fn(source_index)
            local_idx += 1
            if self.heldout_keys is not None and sample[self.sample_key_field] in self.heldout_keys:
                continue

            sample_ids = sample['input_ids']
            n_take = min(self.block_size - len(block_ids), len(sample_ids))
            block_ids.extend(sample_ids[:n_take])

            sample_labels = sample.get('labels')
            if sample_labels is not None:
                if len(sample_labels) != len(sample_ids):
                    raise ValueError('labels missing or wrong length for packed sample')
                if block_labels is None:
                    block_labels = []
                block_labels.extend(sample_labels[:n_take])
            meta_keys = _meta_field_names(sample)
            if meta_keys:
                if block_meta is None:
                    block_meta = {key: [] for key in meta_keys}
                elif set(block_meta) != set(meta_keys):
                    raise ValueError('all packed samples must share the same meta_* fields')
                for key in meta_keys:
                    values = sample[key]
                    if len(values) != len(sample_ids):
                        raise ValueError(f'{key} missing or wrong length for packed sample')
                    block_meta[key].extend(values[:n_take])

        row = {'input_ids': block_ids}
        if block_labels is not None:
            row['labels'] = block_labels
        if block_meta is not None:
            row.update(block_meta)
        return row

    def __len__(self):
        return self.end_block_ordinal - self.start_block_ordinal

    def __getitem__(self, idx):
        idx = int(idx)
        if idx < 0 or idx >= len(self):
            raise IndexError(idx)
        return self._generate_block(self.start_block_ordinal + idx)


class RowsMapExampleFn:

    def __init__(self, rows):
        if not rows:
            raise ValueError('finite train data must contain at least one row')
        self.rows = rows
        self.n_rows = len(rows)

    def __call__(self, index):
        return self.rows[index % self.n_rows]


class CausalLMCollator:

    def __init__(
        self,
        pad_token_id: int = 0,
        packed_sequences: bool = False,
    ):
        self.pad_token_id = pad_token_id
        self.packed_sequences = packed_sequences

    def __call__(self, features: List[dict]) -> Dict[str, torch.Tensor]:
        if not self.packed_sequences:
            return self.call_collator(features)
        return self.call_packed_collator(features)

    def call_collator(self, features: List[dict]) -> Dict[str, torch.Tensor]:
        batch_ids = [f['input_ids'] for f in features]
        max_len = max(len(x) for x in batch_ids)
        batch_size = len(batch_ids)
        has_labels = ['labels' in feature for feature in features]
        if any(has_labels) and not all(has_labels):
            raise ValueError('all samples in a batch must either include labels or omit them')
        meta_keys = sorted({key for feature in features for key in _meta_field_names(feature)})

        input_ids = torch.full((batch_size, max_len), self.pad_token_id, dtype=torch.long)
        attention_mask = torch.zeros(batch_size, max_len, dtype=torch.long)
        labels = torch.full((batch_size, max_len), -100, dtype=torch.long)
        meta_tensors = {
            key: torch.full((batch_size, max_len), -1, dtype=torch.long)
            for key in meta_keys
        }

        for i, ids in enumerate(batch_ids):
            seq_len = len(ids)
            ids_t = torch.tensor(ids, dtype=torch.long)
            input_ids[i, :seq_len] = ids_t
            attention_mask[i, :seq_len] = 1
            if all(has_labels):
                feature_labels = features[i]['labels']
                if len(feature_labels) != seq_len:
                    raise ValueError(f'labels missing or wrong length for sample {i}')
                labels[i, :seq_len] = torch.tensor(feature_labels, dtype=torch.long)
            else:
                labels[i, :seq_len] = ids_t
            for key in meta_keys:
                values = features[i].get(key)
                if values is None or len(values) != seq_len:
                    raise ValueError(f'{key} missing or wrong length for sample {i}')
                meta_tensors[key][i, :seq_len] = torch.tensor(values, dtype=torch.long)

        batch = {'input_ids': input_ids, 'attention_mask': attention_mask, 'labels': labels}
        batch.update(meta_tensors)
        return batch

    def call_packed_collator(self, features: List[dict]) -> Dict[str, torch.Tensor]:
        input_ids = torch.tensor([f['input_ids'] for f in features], dtype=torch.long)
        has_attention_mask = ['attention_mask' in feature for feature in features]
        if any(has_attention_mask) and not all(has_attention_mask):
            raise ValueError('all packed samples must either include attention_mask or omit it')
        if all(has_attention_mask):
            attention_mask = torch.tensor([f['attention_mask'] for f in features], dtype=torch.long)
            if attention_mask.shape != input_ids.shape:
                raise ValueError('attention_mask missing or wrong length for packed sample')
        else:
            attention_mask = torch.ones_like(input_ids, dtype=torch.long)
        has_labels = ['labels' in feature for feature in features]
        if any(has_labels) and not all(has_labels):
            raise ValueError('all packed samples in a batch must either include labels or omit them')
        meta_keys = sorted({key for feature in features for key in _meta_field_names(feature)})

        if all(has_labels):
            labels = torch.tensor([f['labels'] for f in features], dtype=torch.long)
        else:
            labels = input_ids.clone()

        batch = {'input_ids': input_ids, 'attention_mask': attention_mask, 'labels': labels}
        for key in meta_keys:
            batch[key] = torch.tensor([f[key] for f in features], dtype=torch.long)
        return batch

def build_packed_train_dataloader(
    dataset: PackedStatelessDataset,
    collator: CausalLMCollator,
    batch_size: int = 64,
    num_workers: int = 0,
    pin_memory: bool = True,
    seed: int = 0,
) -> DataLoader:
    loader_kwargs = {}
    # if int(num_workers) > 0:
    #     loader_kwargs['prefetch_factor'] = 1
    generator = torch.Generator()
    generator.manual_seed(int(seed))
    return DataLoader(
        dataset,
        batch_size=int(batch_size),
        collate_fn=collator,
        num_workers=int(num_workers),
        pin_memory=bool(pin_memory),
        drop_last=True,
        generator=generator,
        **loader_kwargs,
    )
