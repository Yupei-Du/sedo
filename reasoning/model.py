"""A training-only Qwen3/Gemma backend and explicit output-to-target loss."""

import torch
import torch.nn.functional as F
from transformers import AttentionInterface
from torch.nn.attention.flex_attention import flex_attention

BACKEND = "masked_attention"
compiled_flex = torch.compile(flex_attention)


def attention(
    module,
    query,
    key,
    value,
    attention_mask,
    scaling=None,
    implementation="flex",
    **kwargs
):
    if attention_mask is None:
        raise ValueError("this training backend requires an explicit attention mask")
    # RoPE may promote Q/K to FP32 under mixed precision; V keeps projection dtype.
    query = query.to(value.dtype)
    key = key.to(value.dtype)
    softcap = getattr(module, "attn_logit_softcapping", None)

    def score_mod(score, b, h, q, k):
        return torch.tanh(score / softcap) * softcap

    if kwargs.get("dropout", 0.0):
        raise ValueError(
            "attention dropout must be zero for FlexAttention; not changed automatically"
        )
    if implementation == "flex":
        # Qwen3 needs no softcap/LSE. Calling torch directly avoids coupling the
        # old HF return_lse wrapper to newer torch return_aux APIs.
        out = compiled_flex(
            query,
            key,
            value,
            block_mask=attention_mask,
            scale=scaling,
            score_mod=score_mod if softcap else None,
            enable_gqa=query.shape[1] != key.shape[1],
        )
        return out.transpose(1, 2).contiguous(), None
    if implementation != "dense":
        raise ValueError(implementation)
    # Small CPU correctness oracle; intentionally materializes attention scores.
    groups = query.shape[1] // key.shape[1]
    key = key.repeat_interleave(groups, dim=1)
    value = value.repeat_interleave(groups, dim=1)
    # Disable autocast too: casting inputs alone would still allow BF16 matmuls.
    with torch.autocast(query.device.type, enabled=False):
        scores = (query.float() @ key.float().transpose(-1, -2)) * scaling
        if softcap:
            scores = torch.tanh(scores / softcap) * softcap
        scores = scores.masked_fill(~attention_mask, float("-inf"))
        probs = scores.softmax(dim=-1)
        out = (probs @ value.float()).to(query.dtype)
    return out.transpose(1, 2).contiguous(), None


AttentionInterface.register(BACKEND, attention)
# Prebuilt masks use the standard full_attention/sliding_attention mapping.
# They include causality, document boundaries and tail padding.


def check_model(model):
    if model.config.model_type not in {"qwen3", "gemma3_text"}:
        raise ValueError("only Qwen3 and Gemma3 text are supported")
    if model.config.attention_dropout != 0:
        raise ValueError("nonzero attention dropout is unsupported")
    if model.config.model_type == "qwen3" and any(
        t != "full_attention" for t in model.config.layer_types
    ):
        raise ValueError("sliding-window Qwen3 needs a separate window mask")


def logits_and_loss(model, pack, attention_mask, implementation):
    outputs = model(
        input_ids=pack.input_ids[None],
        position_ids=pack.position_ids[None],
        attention_mask=attention_mask,
        implementation=implementation,
        logits_to_keep=pack.predict_at,
        use_cache=False,
    )
    logits = outputs.logits[0]
    # Explicit predictor positions implement branch targets without the usual labels shift.
    return logits, F.cross_entropy(logits.float(), pack.targets, reduction="sum")


def mask_function(pack):
    """Expand interval bounds once for the kernel; no action IDs or KV copies."""
    pack_length = len(pack.input_ids)
    # e.g., length = [5, 7], first prepend 0 to be [0, 5, 7] then run diff to be [5, 2]
    lengths = torch.diff(pack.segment_ends, prepend=pack.segment_ends.new_zeros(1))
    bounds = []
    for field in (pack.document_starts, pack.prefix_ends, pack.branch_starts):
        expanded = field.repeat_interleave(lengths)
        bounds.append(torch.cat([expanded, field.new_zeros(pack_length - pack.pack_end)]))
    document_start, prefix_end, branch_start = bounds
    # A tensor value avoids recompiling the kernel for every pack occupancy.
    pack_end = pack.input_ids.new_tensor(pack.pack_end)

    def allowed(batch, head, q_idx, kv_idx):
        q = q_idx.clamp(max=pack_length - 1)
        k = kv_idx.clamp(max=pack_length - 1)
        visible = (
            (q < pack_end)
            & (k >= document_start[q])
            & (k <= q)
            & ((k < prefix_end[q]) | (k >= branch_start[q]))
        )
        # Padding queries get only a self edge: no all-masked softmax rows,
        # no cross-document information, and no supervised padding outputs.
        padding_self = (q >= pack_end) & (q == k)
        return (q_idx < pack_length) & (kv_idx < pack_length) & (visible | padding_self)

    return allowed


def make_attention_mask(pack, implementation, sliding_window=None):
    causal_allowed = mask_function(pack)
    positions = pack.position_ids
    pack_length = len(pack.input_ids)

    def allowed(b, h, q, k):
        valid = causal_allowed(b, h, q, k)
        if sliding_window is not None:
            valid = valid & (
                (positions[q.clamp(max=pack_length - 1)] - positions[k.clamp(max=pack_length - 1)])
                < sliding_window
            )
        return valid

    if implementation == "dense":
        idx = torch.arange(pack_length, device=pack.input_ids.device)
        return allowed(0, 0, idx[:, None], idx[None, :])
    if implementation != "flex":
        raise ValueError(implementation)
    from torch.nn.attention.flex_attention import create_block_mask

    return create_block_mask(
        allowed, B=1, H=None, Q_LEN=pack_length, KV_LEN=pack_length, device=pack.input_ids.device
    )
