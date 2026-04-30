"""
Decoupled cross-attention processor with K property streams.

One base text attention path (frozen weights, shared with the UNet) plus K
additive property paths. Each property has its own learnable to_k_ip / to_v_ip
Linear, shares Q with the UNet. Adapted from IP-Adapter's IPAttnProcessor2_0.

Expected encoder_hidden_states layout at call time:

    [ text_tokens (77) | prop_0 (Q) | prop_1 (Q) | ... | prop_{K-1} (Q) ]

Total property tokens = sum(num_tokens_per_prop). The processor slices the
trailing property tokens out internally; the caller just concatenates them.
"""

from typing import Dict, List, Optional, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F


class HDAttnProcessor(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        cross_attention_dim: int,
        property_names: Sequence[str],
        num_tokens_per_prop: Sequence[int],
        scale: float = 1.0,
    ):
        super().__init__()
        assert hasattr(F, "scaled_dot_product_attention"), (
            "HDAttnProcessor requires torch>=2.0 (F.scaled_dot_product_attention)."
        )
        assert len(property_names) == len(num_tokens_per_prop), (
            "property_names and num_tokens_per_prop must be the same length"
        )

        self.hidden_size = hidden_size
        self.cross_attention_dim = cross_attention_dim
        self.property_names: List[str] = list(property_names)
        self.num_tokens_per_prop: List[int] = list(num_tokens_per_prop)

        self.register_buffer(
            "_scale_buf", torch.tensor(float(scale)), persistent=False
        )
        self.scales: Dict[str, float] = {p: float(scale) for p in self.property_names}

        self.to_k_ip = nn.ModuleDict(
            {
                p: nn.Linear(cross_attention_dim, hidden_size, bias=False)
                for p in self.property_names
            }
        )
        self.to_v_ip = nn.ModuleDict(
            {
                p: nn.Linear(cross_attention_dim, hidden_size, bias=False)
                for p in self.property_names
            }
        )

    @property
    def total_prop_tokens(self) -> int:
        return sum(self.num_tokens_per_prop)

    def set_scale(self, scale, property_name: Optional[str] = None):
        """At inference time, set per-property or global scale. Does not
        affect gradients (pure scalar multipliers on the adapter path)."""
        if property_name is None:
            if isinstance(scale, dict):
                for p, s in scale.items():
                    if p in self.scales:
                        self.scales[p] = float(s)
            else:
                for p in self.property_names:
                    self.scales[p] = float(scale)
        else:
            assert property_name in self.scales, f"unknown property {property_name}"
            self.scales[property_name] = float(scale)

    def __call__(
        self,
        attn,
        hidden_states: torch.Tensor,
        encoder_hidden_states: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        temb: Optional[torch.Tensor] = None,
        *args,
        **kwargs,
    ) -> torch.Tensor:
        residual = hidden_states

        if getattr(attn, "spatial_norm", None) is not None:
            hidden_states = attn.spatial_norm(hidden_states, temb)

        input_ndim = hidden_states.ndim
        if input_ndim == 4:
            batch_size, channel, height, width = hidden_states.shape
            hidden_states = hidden_states.view(batch_size, channel, height * width).transpose(1, 2)

        batch_size, _, _ = (
            hidden_states.shape if encoder_hidden_states is None else encoder_hidden_states.shape
        )

        if attention_mask is not None:
            q_len = hidden_states.shape[1]
            attention_mask = attn.prepare_attention_mask(attention_mask, q_len, batch_size)
            attention_mask = attention_mask.view(batch_size, attn.heads, -1, attention_mask.shape[-1])

        if attn.group_norm is not None:
            hidden_states = attn.group_norm(hidden_states.transpose(1, 2)).transpose(1, 2)

        query = attn.to_q(hidden_states)

        if encoder_hidden_states is None:
            encoder_hidden_states = hidden_states

        total_prop = self.total_prop_tokens
        end_text = encoder_hidden_states.shape[1] - total_prop
        if end_text < 0:
            raise ValueError(
                f"encoder_hidden_states length {encoder_hidden_states.shape[1]} "
                f"< total property tokens {total_prop}. "
                f"Did you forget to concatenate property tokens?"
            )
        text_hidden = encoder_hidden_states[:, :end_text]

        prop_hidden: Dict[str, torch.Tensor] = {}
        offset = end_text
        for p, n in zip(self.property_names, self.num_tokens_per_prop):
            prop_hidden[p] = encoder_hidden_states[:, offset : offset + n]
            offset += n

        if attn.norm_cross:
            text_hidden = attn.norm_encoder_hidden_states(text_hidden)

        key = attn.to_k(text_hidden)
        value = attn.to_v(text_hidden)

        inner_dim = key.shape[-1]
        head_dim = inner_dim // attn.heads

        q = query.view(batch_size, -1, attn.heads, head_dim).transpose(1, 2)
        k = key.view(batch_size, -1, attn.heads, head_dim).transpose(1, 2)
        v = value.view(batch_size, -1, attn.heads, head_dim).transpose(1, 2)

        hidden_states = F.scaled_dot_product_attention(
            q, k, v, attn_mask=attention_mask, dropout_p=0.0, is_causal=False
        )
        hidden_states = hidden_states.transpose(1, 2).reshape(
            batch_size, -1, attn.heads * head_dim
        ).to(query.dtype)

        for p in self.property_names:
            s = self.scales[p]
            # Skip rather than multiply by zero: 0.0 * NaN = NaN would leak a
            # bad prop stream into the residual even when fully gated off.
            if s == 0.0:
                continue
            ip_k = self.to_k_ip[p](prop_hidden[p])
            ip_v = self.to_v_ip[p](prop_hidden[p])
            ip_k = ip_k.view(batch_size, -1, attn.heads, head_dim).transpose(1, 2)
            ip_v = ip_v.view(batch_size, -1, attn.heads, head_dim).transpose(1, 2)
            ip_out = F.scaled_dot_product_attention(
                q, ip_k, ip_v, attn_mask=None, dropout_p=0.0, is_causal=False
            )
            ip_out = ip_out.transpose(1, 2).reshape(
                batch_size, -1, attn.heads * head_dim
            ).to(query.dtype)
            hidden_states = hidden_states + s * ip_out

        hidden_states = attn.to_out[0](hidden_states)
        hidden_states = attn.to_out[1](hidden_states)

        if input_ndim == 4:
            hidden_states = hidden_states.transpose(-1, -2).reshape(
                batch_size, channel, height, width
            )
        if attn.residual_connection:
            hidden_states = hidden_states + residual
        hidden_states = hidden_states / attn.rescale_output_factor
        return hidden_states
