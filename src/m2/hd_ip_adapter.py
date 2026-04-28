"""
Training wrapper that glues:
  - frozen SD v1.5 UNet
  - 4 Perceiver-Resamplers (one per property)
  - K decoupled cross-attention processors (HDAttnProcessor) injected into
    the UNet's cross-attention layers

plus a helper `install_hd_adapter` that walks the UNet's attn_processors,
replaces cross-attn (attn2) processors with HDAttnProcessor, leaves self-attn
(attn1) with the default AttnProcessor2_0, and warm-starts to_k_ip / to_v_ip
from the UNet's own to_k / to_v weights.
"""

from typing import Dict, List, Optional, Sequence

import torch
import torch.nn as nn
from diffusers.models.attention_processor import AttnProcessor2_0

from .hd_attn_processor import HDAttnProcessor
from .resampler import PropertyResamplerBank


def _cross_attention_hidden_size(unet, name: str) -> int:
    """Mirror of IP-Adapter's hidden-size resolution for diffusers UNet2D."""
    if name.startswith("mid_block"):
        return unet.config.block_out_channels[-1]
    if name.startswith("up_blocks"):
        block_id = int(name[len("up_blocks.")])
        return list(reversed(unet.config.block_out_channels))[block_id]
    if name.startswith("down_blocks"):
        block_id = int(name[len("down_blocks.")])
        return unet.config.block_out_channels[block_id]
    raise ValueError(f"Unexpected attn processor name: {name}")


def install_hd_adapter(
    unet,
    property_names: Sequence[str],
    num_tokens_per_prop: Sequence[int],
    scale: float = 1.0,
    warm_start: bool = True,
) -> nn.ModuleList:
    """
    Replace every cross-attention processor in `unet` with an `HDAttnProcessor`.
    Leaves self-attention (attn1.*) with the default AttnProcessor2_0.

    Returns an nn.ModuleList of the HDAttnProcessor modules (so the optimizer
    can grab their parameters). If `warm_start=True`, to_k_ip / to_v_ip are
    initialized from the UNet's own text K/V at that layer — a strong prior
    since property tokens live in the same 768-d CLIP-text space.
    """
    cross_attention_dim = unet.config.cross_attention_dim
    attn_procs: Dict[str, nn.Module] = {}
    trainable: List[HDAttnProcessor] = []

    for name in unet.attn_processors.keys():
        is_cross = name.endswith("attn2.processor")
        if not is_cross:
            attn_procs[name] = AttnProcessor2_0()
            continue

        hidden_size = _cross_attention_hidden_size(unet, name)
        proc = HDAttnProcessor(
            hidden_size=hidden_size,
            cross_attention_dim=cross_attention_dim,
            property_names=property_names,
            num_tokens_per_prop=num_tokens_per_prop,
            scale=scale,
        )

        if warm_start:
            parent_name = name[: -len(".processor")]
            parent = unet.get_submodule(parent_name)
            with torch.no_grad():
                for p in property_names:
                    proc.to_k_ip[p].weight.copy_(parent.to_k.weight.detach())
                    proc.to_v_ip[p].weight.copy_(parent.to_v.weight.detach())

        attn_procs[name] = proc
        trainable.append(proc)

    unet.set_attn_processor(attn_procs)
    return nn.ModuleList(trainable)


class HDIPAdapter(nn.Module):
    """
    Training-time module. Forward runs one DDPM step:

        prop_tokens = resampler_bank(prop_feats)                  # (B, K*Q, 768)
        cond = concat([text_embeds, prop_tokens], dim=1)
        noise_pred = unet(noisy_latents, t, cond).sample

    `adapter_modules` is kept as a plain attribute so that the installed
    HDAttnProcessors are registered as parameters of this wrapper (diffusers
    does not register processors as UNet submodules by default).
    """

    def __init__(
        self,
        unet,
        resampler_bank: PropertyResamplerBank,
        adapter_modules: nn.ModuleList,
    ):
        super().__init__()
        self.unet = unet
        self.resampler_bank = resampler_bank
        self.adapter_modules = adapter_modules

    def encode_prop(
        self,
        prop_feats: Dict[str, torch.Tensor],
        drop_mask: Optional[Dict[str, torch.Tensor]] = None,
    ) -> torch.Tensor:
        return self.resampler_bank(prop_feats, drop_mask=drop_mask)

    def forward(
        self,
        noisy_latents: torch.Tensor,
        timesteps: torch.Tensor,
        text_embeds: torch.Tensor,
        prop_feats: Dict[str, torch.Tensor],
        prop_tokens: Optional[torch.Tensor] = None,
        drop_mask: Optional[Dict[str, torch.Tensor]] = None,
    ) -> torch.Tensor:
        if prop_tokens is None:
            prop_tokens = self.encode_prop(prop_feats, drop_mask=drop_mask)
        encoder_hidden_states = torch.cat([text_embeds, prop_tokens], dim=1)
        return self.unet(noisy_latents, timesteps, encoder_hidden_states).sample

    def trainable_parameters(self):
        yield from self.resampler_bank.parameters()
        yield from self.adapter_modules.parameters()

    def state_dict_for_save(self) -> Dict[str, torch.Tensor]:
        """Only the trainable parts — UNet / VAE / text encoder are frozen."""
        sd: Dict[str, torch.Tensor] = {}
        for k, v in self.resampler_bank.state_dict().items():
            sd[f"resampler_bank.{k}"] = v.detach().cpu()
        for i, m in enumerate(self.adapter_modules):
            for k, v in m.state_dict().items():
                sd[f"adapter_modules.{i}.{k}"] = v.detach().cpu()
        return sd

    def load_state_dict_for_save(self, sd: Dict[str, torch.Tensor], strict: bool = True):
        resampler_sd, adapter_sd = {}, {}
        for k, v in sd.items():
            if k.startswith("resampler_bank."):
                resampler_sd[k[len("resampler_bank."):]] = v
            elif k.startswith("adapter_modules."):
                rest = k[len("adapter_modules."):]
                idx_str, sub = rest.split(".", 1)
                adapter_sd.setdefault(int(idx_str), {})[sub] = v
            else:
                if strict:
                    raise KeyError(f"unexpected key {k}")
        self.resampler_bank.load_state_dict(resampler_sd, strict=strict)
        for i, m in enumerate(self.adapter_modules):
            m.load_state_dict(adapter_sd.get(i, {}), strict=strict)
