"""
Shared building blocks used by all M2 model variants.

  - HDAttnProcessor   : decoupled cross-attn that consumes K property streams
                        in addition to the text K/V (frozen base UNet path).
  - HDIPAdapter        : training/inference wrapper that runs
                            prop_tokens = encoder(prop_feats)
                            cond = concat(text, prop_tokens)
                            unet(noisy_latents, t, cond)
  - install_hd_adapter : walks UNet's cross-attn layers and replaces every
                         cross-attn processor with an HDAttnProcessor; leaves
                         self-attn alone.

Variants supply their own `encoder` (resampler bank, MLP bank, …) — see
ip_adapter_plus.py and paper_baseline.py.
"""

from typing import Dict, List, Optional, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F
from diffusers.models.attention_processor import AttnProcessor2_0


# ----------------------------------------------------------------------------
# Decoupled cross-attention processor
# ----------------------------------------------------------------------------


class HDAttnProcessor(nn.Module):
    """
    Decoupled cross-attention with K additive property streams. Encoder
    hidden states layout at call time:

        [ text (77) | prop_0 (Q_0) | prop_1 (Q_1) | ... | prop_{K-1} (Q_{K-1}) ]
    """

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
        assert len(property_names) == len(num_tokens_per_prop)

        self.hidden_size = hidden_size
        self.cross_attention_dim = cross_attention_dim
        self.property_names: List[str] = list(property_names)
        self.num_tokens_per_prop: List[int] = list(num_tokens_per_prop)
        self.scales: Dict[str, float] = {p: float(scale) for p in self.property_names}

        self.to_k_ip = nn.ModuleDict(
            {p: nn.Linear(cross_attention_dim, hidden_size, bias=False) for p in self.property_names}
        )
        self.to_v_ip = nn.ModuleDict(
            {p: nn.Linear(cross_attention_dim, hidden_size, bias=False) for p in self.property_names}
        )

    @property
    def total_prop_tokens(self) -> int:
        return sum(self.num_tokens_per_prop)

    def set_scale(self, scale, property_name: Optional[str] = None):
        if property_name is None:
            if isinstance(scale, dict):
                for p, s in scale.items():
                    if p in self.scales:
                        self.scales[p] = float(s)
            else:
                for p in self.property_names:
                    self.scales[p] = float(scale)
        else:
            self.scales[property_name] = float(scale)

    def __call__(self, attn, hidden_states, encoder_hidden_states=None,
                 attention_mask=None, temb=None, *args, **kwargs) -> torch.Tensor:
        residual = hidden_states
        if getattr(attn, "spatial_norm", None) is not None:
            hidden_states = attn.spatial_norm(hidden_states, temb)

        input_ndim = hidden_states.ndim
        if input_ndim == 4:
            B, C, H, W = hidden_states.shape
            hidden_states = hidden_states.view(B, C, H * W).transpose(1, 2)

        batch_size = (hidden_states.shape if encoder_hidden_states is None else encoder_hidden_states.shape)[0]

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
                f"< total property tokens {total_prop}."
            )
        text_hidden = encoder_hidden_states[:, :end_text]
        prop_hidden: Dict[str, torch.Tensor] = {}
        offset = end_text
        for p, n in zip(self.property_names, self.num_tokens_per_prop):
            prop_hidden[p] = encoder_hidden_states[:, offset:offset + n]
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
        ).transpose(1, 2).reshape(batch_size, -1, attn.heads * head_dim).to(query.dtype)

        for p in self.property_names:
            ip_k = self.to_k_ip[p](prop_hidden[p])
            ip_v = self.to_v_ip[p](prop_hidden[p])
            ip_k = ip_k.view(batch_size, -1, attn.heads, head_dim).transpose(1, 2)
            ip_v = ip_v.view(batch_size, -1, attn.heads, head_dim).transpose(1, 2)
            ip_out = F.scaled_dot_product_attention(
                q, ip_k, ip_v, attn_mask=None, dropout_p=0.0, is_causal=False
            ).transpose(1, 2).reshape(batch_size, -1, attn.heads * head_dim).to(query.dtype)
            hidden_states = hidden_states + self.scales[p] * ip_out

        hidden_states = attn.to_out[0](hidden_states)
        hidden_states = attn.to_out[1](hidden_states)

        if input_ndim == 4:
            hidden_states = hidden_states.transpose(-1, -2).reshape(B, C, H, W)
        if attn.residual_connection:
            hidden_states = hidden_states + residual
        return hidden_states / attn.rescale_output_factor


# ----------------------------------------------------------------------------
# install_hd_adapter — walks UNet, swaps cross-attn processors
# ----------------------------------------------------------------------------


def _cross_attention_hidden_size(unet, name: str) -> int:
    """Mirror of IP-Adapter's hidden-size resolution for diffusers UNet2D.

    Processor names look like e.g.
        "down_blocks.0.attentions.0.transformer_blocks.0.attn2.processor"
        "up_blocks.3.attentions.1.transformer_blocks.0.attn2.processor"
        "mid_block.attentions.0.transformer_blocks.0.attn2.processor"
    The block index is the SECOND dotted component — never multi-digit in
    SD v1.5 — so single-character indexing right after the prefix is fine.
    """
    if name.startswith("mid_block"):
        return unet.config.block_out_channels[-1]
    if name.startswith("up_blocks"):
        return list(reversed(unet.config.block_out_channels))[int(name[len("up_blocks.")])]
    if name.startswith("down_blocks"):
        return unet.config.block_out_channels[int(name[len("down_blocks.")])]
    raise ValueError(f"Unexpected attn processor name: {name}")


def install_hd_adapter(
    unet,
    property_names: Sequence[str],
    num_tokens_per_prop: Sequence[int],
    scale: float = 1.0,
    warm_start: bool = True,
) -> nn.ModuleList:
    cross_attention_dim = unet.config.cross_attention_dim
    attn_procs: Dict[str, nn.Module] = {}
    trainable: List[HDAttnProcessor] = []
    for name in unet.attn_processors.keys():
        if not name.endswith("attn2.processor"):
            attn_procs[name] = AttnProcessor2_0()
            continue
        proc = HDAttnProcessor(
            hidden_size=_cross_attention_hidden_size(unet, name),
            cross_attention_dim=cross_attention_dim,
            property_names=property_names,
            num_tokens_per_prop=num_tokens_per_prop,
            scale=scale,
        )
        if warm_start:
            parent = unet.get_submodule(name[: -len(".processor")])
            with torch.no_grad():
                for p in property_names:
                    proc.to_k_ip[p].weight.copy_(parent.to_k.weight.detach())
                    proc.to_v_ip[p].weight.copy_(parent.to_v.weight.detach())
        attn_procs[name] = proc
        trainable.append(proc)
    unet.set_attn_processor(attn_procs)
    return nn.ModuleList(trainable)


# ----------------------------------------------------------------------------
# HDIPAdapter — generic over the property encoder
# ----------------------------------------------------------------------------


class HDIPAdapter(nn.Module):
    """Generic wrapper for any "property encoder" (resampler bank or MLP bank).

    The encoder must:
      - have `.property_names`
      - have `.tokens_per_property` (List[int])
      - take prop_feats: Dict[name, Tensor] and return Tensor(B, sum(Q), D)
    """

    def __init__(self, unet, encoder: nn.Module, adapter_modules: nn.ModuleList):
        super().__init__()
        self.unet = unet
        self.encoder = encoder
        self.adapter_modules = adapter_modules

    def encode_prop(
        self,
        prop_feats: Dict[str, torch.Tensor],
        drop_mask: Optional[Dict[str, torch.Tensor]] = None,
    ) -> torch.Tensor:
        return self.encoder(prop_feats, drop_mask=drop_mask)

    def forward(
        self,
        noisy_latents,
        timesteps,
        text_embeds,
        prop_feats,
        prop_tokens=None,
        prop_drop_mask: Optional[Dict[str, torch.Tensor]] = None,
    ) -> torch.Tensor:
        if prop_tokens is None:
            prop_tokens = self.encode_prop(prop_feats, drop_mask=prop_drop_mask)
        encoder_hidden_states = torch.cat([text_embeds, prop_tokens], dim=1)
        return self.unet(noisy_latents, timesteps, encoder_hidden_states).sample

    def trainable_parameters(self):
        yield from self.encoder.parameters()
        yield from self.adapter_modules.parameters()

    def state_dict_for_save(self) -> Dict[str, torch.Tensor]:
        sd: Dict[str, torch.Tensor] = {}
        for k, v in self.encoder.state_dict().items():
            sd[f"encoder.{k}"] = v.detach().cpu()
        for i, m in enumerate(self.adapter_modules):
            for k, v in m.state_dict().items():
                sd[f"adapter_modules.{i}.{k}"] = v.detach().cpu()
        return sd

    def load_state_dict_for_save(self, sd: Dict[str, torch.Tensor], strict: bool = True):
        # Backwards-compat: old v1/v2 checkpoints used `resampler_bank.*`. Re-map.
        encoder_sd, adapter_sd = {}, {}
        for k, v in sd.items():
            if k.startswith("encoder."):
                encoder_sd[k[len("encoder."):]] = v
            elif k.startswith("resampler_bank."):
                encoder_sd[k[len("resampler_bank."):]] = v
            elif k.startswith("adapter_modules."):
                rest = k[len("adapter_modules."):]
                idx_str, sub = rest.split(".", 1)
                adapter_sd.setdefault(int(idx_str), {})[sub] = v
            else:
                if strict:
                    raise KeyError(f"unexpected key {k}")
        self.encoder.load_state_dict(encoder_sd, strict=strict)
        for i, m in enumerate(self.adapter_modules):
            m.load_state_dict(adapter_sd.get(i, {}), strict=strict)
