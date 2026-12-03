import os
import random
import warnings

import numpy as np
import torch
import torch.nn.functional as F


def metric_is_better(metric_name, candidate, best_so_far):
    if best_so_far is None:
        return True
    if str(metric_name).endswith('loss'):
        return candidate < best_so_far
    return candidate > best_so_far


def sync_optimizer_lrs_with_scheduler(optimizer, scheduler):
    set_optimizer_lrs(optimizer, scheduler.get_last_lr())


def set_optimizer_lrs(optimizer, lrs, *, set_initial_lrs=False):
    lrs = [float(lr) for lr in lrs]
    if len(optimizer.param_groups) != len(lrs):
        raise ValueError(
            f'optimizer param group count {len(optimizer.param_groups)} does not match lr count {len(lrs)}'
        )
    for group, lr in zip(optimizer.param_groups, lrs):
        group['lr'] = float(lr)
        if set_initial_lrs:
            group['initial_lr'] = float(lr)


def align_scheduler_to_global_step(optimizer, scheduler, global_step):
    global_step = int(global_step)
    if global_step <= 0:
        return
    with warnings.catch_warnings():
        warnings.filterwarnings(
            'ignore',
            message=r'Detected call of `lr_scheduler.step\(\)` before `optimizer.step\(\)`.*',
            category=UserWarning,
        )
        warnings.filterwarnings(
            'ignore',
            message=r'The epoch parameter in `scheduler.step\(\)` was not necessary.*',
            category=UserWarning,
        )
        scheduler.step(global_step)
    sync_optimizer_lrs_with_scheduler(optimizer, scheduler)


def resolve_num_loops(depth_scheduler, global_step):
    return int(depth_scheduler(step=global_step))


def maybe_abs_path(path):
    if path is None:
        return None
    path = str(path).strip()
    return os.path.abspath(path) if path else None


def load_rng_state(path):
    rng_state = torch.load(path, map_location='cpu', weights_only=False)
    random.setstate(rng_state['python'])
    np.random.set_state(rng_state['numpy'])
    torch.random.set_rng_state(rng_state['cpu'])
    if torch.cuda.is_available():
        torch.cuda.set_rng_state_all(rng_state['cuda'])


def stack_tensors_with_padding(tensors, pad_value):
    max_len = max(tensor.size(1) for tensor in tensors)
    padded_tensors = []
    for tensor in tensors:
        if tensor.size(1) == max_len:
            padded_tensors.append(tensor)
            continue
        pad = torch.full(
            (tensor.size(0), max_len - tensor.size(1)),
            pad_value,
            dtype=tensor.dtype,
        )
        padded_tensors.append(torch.cat([tensor, pad], dim=1))
    return torch.cat(padded_tensors, dim=0)


def compute_token_losses(logits, labels):
    shift_logits = logits[..., :-1, :].contiguous()
    shift_labels = labels[..., 1:].contiguous()
    shift_loss = F.cross_entropy(
        shift_logits.reshape(-1, shift_logits.size(-1)),
        shift_labels.reshape(-1),
        ignore_index=-100,
        reduction='none',
    ).reshape_as(shift_labels)
    shift_loss = shift_loss.masked_fill(shift_labels == -100, 0)
    token_loss = shift_logits.new_zeros(labels.shape)
    token_loss[..., 1:] = shift_loss
    return token_loss


def _valid_future_offset_mask(
    labels,
    attention_mask,
    document_ids,
    supervision_span_ids,
    offset,
):
    """Return valid source positions for one future-token offset."""
    sequence_length = int(labels.shape[1])
    valid = labels[:, offset:] != -100
    valid &= labels[:, 1 : sequence_length - offset + 1] != -100
    valid &= attention_mask[:, :-offset].bool()
    valid &= attention_mask[:, offset:].bool()
    valid &= document_ids[:, :-offset] == document_ids[:, offset:]
    valid &= (
        supervision_span_ids[:, 1 : sequence_length - offset + 1]
        == supervision_span_ids[:, offset:]
    )
    return valid


def compute_future_token_loss_sum(
    future_logits,
    input_ids,
    labels,
    attention_mask,
    *,
    bos_token_id,
):
    """Sum ordered MTP losses within contiguous supervised responses."""
    if future_logits.ndim != 4:
        raise ValueError('future_logits must have shape [batch, sequence, heads, vocab]')
    if future_logits.shape[:2] != labels.shape:
        raise ValueError('future_logits and labels must have matching batch and sequence dimensions')

    document_ids = (input_ids == int(bos_token_id)).cumsum(dim=-1)
    supervision_span_ids = (labels == -100).cumsum(dim=-1)
    loss_sum = future_logits.sum() * 0.0
    target_count = 0
    sequence_length = int(labels.shape[1])

    for head_index in range(int(future_logits.shape[2])):
        offset = head_index + 1
        if offset >= sequence_length:
            break
        targets = labels[:, offset:]
        valid = _valid_future_offset_mask(
            labels,
            attention_mask,
            document_ids,
            supervision_span_ids,
            offset,
        )
        if not bool(valid.any()):
            continue

        logits = future_logits[:, :-offset, head_index, :]
        token_losses = F.cross_entropy(
            logits.reshape(-1, logits.shape[-1]),
            targets.reshape(-1),
            ignore_index=-100,
            reduction='none',
        ).reshape_as(targets)
        loss_sum = loss_sum + token_losses[valid].sum()
        target_count += int(valid.sum().detach().cpu().item())

    return loss_sum, target_count


def compute_future_bow_loss_sum(
    bow_logits,
    input_ids,
    labels,
    attention_mask,
    *,
    bos_token_id,
    future_bow_window,
    vocabulary_token_ids,
):
    """Predict future token types at offsets 2 through ``future_bow_window``."""
    if bow_logits.ndim != 3:
        raise ValueError('bow_logits must have shape [batch, sequence, vocab]')
    if bow_logits.shape[:2] != labels.shape:
        raise ValueError('bow_logits and labels must have matching batch and sequence dimensions')
    if int(future_bow_window) < 2:
        raise ValueError('future_bow_window must be >= 2')

    batch_size, sequence_length, vocab_size = bow_logits.shape
    vocabulary_token_ids = torch.as_tensor(
        vocabulary_token_ids,
        dtype=torch.long,
        device=bow_logits.device,
    )
    if vocabulary_token_ids.ndim != 1 or vocabulary_token_ids.numel() == 0:
        raise ValueError('vocabulary_token_ids must be a non-empty one-dimensional sequence')
    if (
        int(vocabulary_token_ids.min().item()) < 0
        or int(vocabulary_token_ids.max().item()) >= int(vocab_size)
    ):
        raise ValueError('vocabulary_token_ids contains an ID outside the logits vocabulary')
    if int(vocabulary_token_ids.unique().numel()) != int(vocabulary_token_ids.numel()):
        raise ValueError('vocabulary_token_ids must not contain duplicates')

    document_ids = (input_ids == int(bos_token_id)).cumsum(dim=-1)
    supervision_span_ids = (labels == -100).cumsum(dim=-1)
    anchor_has_target = torch.zeros_like(labels, dtype=torch.bool)
    valid_by_offset = []

    for offset in range(2, min(int(future_bow_window), int(sequence_length) - 1) + 1):
        valid = _valid_future_offset_mask(
            labels,
            attention_mask,
            document_ids,
            supervision_span_ids,
            offset,
        )
        valid_by_offset.append((offset, valid))
        anchor_has_target[:, :-offset] |= valid

    anchor_count = int(anchor_has_target.sum().detach().cpu().item())
    if anchor_count == 0:
        return bow_logits.sum() * 0.0, 0, 0, 0

    anchor_rows = torch.full(
        (batch_size, sequence_length),
        -1,
        dtype=torch.long,
        device=bow_logits.device,
    )
    anchor_rows[anchor_has_target] = torch.arange(anchor_count, device=bow_logits.device)
    token_to_column = torch.full(
        (vocab_size,),
        -1,
        dtype=torch.long,
        device=bow_logits.device,
    )
    token_to_column[vocabulary_token_ids] = torch.arange(
        vocabulary_token_ids.numel(),
        device=bow_logits.device,
    )
    targets = torch.zeros(
        (anchor_count, vocabulary_token_ids.numel()),
        dtype=torch.bool,
        device=bow_logits.device,
    )
    for offset, valid in valid_by_offset:
        batch_indices, source_positions = valid.nonzero(as_tuple=True)
        rows = anchor_rows[batch_indices, source_positions]
        token_ids = labels[batch_indices, source_positions + offset]
        columns = token_to_column[token_ids]
        if bool((columns < 0).any()):
            raise ValueError('future BoW target is not present in vocabulary_token_ids')
        targets[rows, columns] = True

    selected_logits = bow_logits[anchor_has_target][:, vocabulary_token_ids]
    loss_sum = F.binary_cross_entropy_with_logits(
        selected_logits,
        targets.to(dtype=selected_logits.dtype),
        reduction='sum',
    )
    binary_target_count = anchor_count * int(vocabulary_token_ids.numel())
    positive_type_count = int(targets.sum().detach().cpu().item())
    return loss_sum, binary_target_count, anchor_count, positive_type_count
