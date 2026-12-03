"""Parameter-matched model branches for MTP and future-summary prediction."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn as nn
from transformers.modeling_outputs import CausalLMOutputWithPast

from .modeling_llama_canon import LlamaCanonForCausalLM


@dataclass
class FuturePredictionCausalLMOutputWithPast(CausalLMOutputWithPast):
    future_logits: Optional[torch.FloatTensor] = None


class FuturePredictionLlamaCanonForCausalLM(LlamaCanonForCausalLM):
    """Split a fixed block budget into a shared trunk and prediction branches.

    A depth-D model becomes a shared trunk of D-n blocks followed by n
    independent one-block heads. All heads share the final normalization and
    vocabulary projection. Evaluation runs only the ordinary next-token head.
    """

    def __init__(self, config, *, num_prediction_heads: int):
        super().__init__(config)
        num_prediction_heads = int(num_prediction_heads)
        all_blocks = list(self.model.layers)
        if not 1 <= num_prediction_heads <= len(all_blocks):
            raise ValueError(
                f'num_prediction_heads must be between 1 and {len(all_blocks)}, '
                f'got {num_prediction_heads}'
            )

        self.num_prediction_heads = num_prediction_heads
        self.model.layers = nn.ModuleList(all_blocks[:-num_prediction_heads])
        self.prediction_heads = nn.ModuleList(all_blocks[-num_prediction_heads:])

    def forward(
        self,
        input_ids: torch.LongTensor,
        attention_mask: torch.Tensor | None = None,
        labels: torch.LongTensor | None = None,
        num_logits_to_keep: int = 0,
        return_dict: bool | None = None,
        use_cache: bool | None = None,
        **kwargs,
    ) -> FuturePredictionCausalLMOutputWithPast:
        if return_dict is False:
            raise ValueError('future-prediction model only supports return_dict=True')
        if use_cache:
            raise ValueError('future-prediction model does not support key-value caching')

        ops = llama_canon_ops(self)
        hidden, ctx = ops['prepare'](input_ids, attention_mask)
        for block in self.model.layers:
            hidden = ops['call_layer'](block, hidden, ctx)

        heads = self.prediction_heads if self.training else self.prediction_heads[:1]
        head_logits = []
        for block in heads:
            head_hidden = ops['call_layer'](block, hidden, ctx)
            head_hidden = self.model.norm(head_hidden)
            if int(num_logits_to_keep) > 0:
                head_hidden = head_hidden[:, -int(num_logits_to_keep) :, :]
            head_logits.append(self.lm_head(head_hidden))

        logits = head_logits[0]
        future_logits = torch.stack(head_logits, dim=2) if self.training else None
        loss = None
        if labels is not None:
            loss = self.loss_function(
                logits=logits,
                labels=labels,
                vocab_size=self.config.vocab_size,
                **kwargs,
            )

        return FuturePredictionCausalLMOutputWithPast(
            loss=loss,
            logits=logits,
            future_logits=future_logits,
        )


def llama_canon_ops(model: LlamaCanonForCausalLM) -> dict:
    """Expose the small set of Canon operations needed by custom forward paths."""
    decoder = model.model

    def prepare(input_ids, attention_mask):
        hidden = decoder.embed_tokens(input_ids)
        cache_position = torch.arange(input_ids.shape[1], device=input_ids.device)
        position_ids = cache_position.unsqueeze(0)
        causal_mask = decoder._update_causal_mask(
            attention_mask,
            hidden,
            cache_position,
            None,
            False,
        )
        original_attention_mask = attention_mask
        if original_attention_mask is not None and original_attention_mask.all():
            original_attention_mask = None
        return hidden, {
            'attention_mask': causal_mask,
            'old_attention_mask': original_attention_mask,
            'position_ids': position_ids,
            'cache_position': cache_position,
            'position_embeddings': decoder.rotary_emb(hidden, position_ids),
        }

    def call_layer(layer, hidden, ctx):
        return layer(
            hidden,
            attention_mask=ctx['attention_mask'],
            old_attention_mask=ctx['old_attention_mask'],
            position_ids=ctx['position_ids'],
            past_key_value=None,
            output_attentions=False,
            use_cache=False,
            cache_position=ctx['cache_position'],
            position_embeddings=ctx['position_embeddings'],
        )[0]

    return {
        'layers': decoder.layers,
        'prepare': prepare,
        'call_layer': call_layer,
        'norm': decoder.norm,
        'head': model.lm_head,
    }
