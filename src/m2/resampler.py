"""
Perceiver-Resampler for compressing per-property patch token sequences.

Adapted from tencent-ailab/IP-Adapter (ip_adapter/resampler.py), which is itself
adapted from open_flamingo and imagen-pytorch. Licensed under Apache 2.0.
The `Resampler` class is kept faithful to the IP-Adapter reference so that
we can inherit their well-tuned init scheme; we then wrap K=4 independent
resamplers in `PropertyResamplerBank` for the HD-CLIP-Gen design.
"""

import math
from typing import Dict, Iterable, List, Optional

import torch
import torch.nn as nn


def _feed_forward(dim: int, mult: int = 4) -> nn.Sequential:
    inner_dim = int(dim * mult)
    return nn.Sequential(
        nn.LayerNorm(dim),
        nn.Linear(dim, inner_dim, bias=False),
        nn.GELU(),
        nn.Linear(inner_dim, dim, bias=False),
    )


def _reshape_tensor(x: torch.Tensor, heads: int) -> torch.Tensor:
    bs, length, _ = x.shape
    x = x.view(bs, length, heads, -1)
    x = x.transpose(1, 2)
    return x.reshape(bs, heads, length, -1)


class PerceiverAttention(nn.Module):
    def __init__(self, *, dim: int, dim_head: int = 64, heads: int = 8):
        super().__init__()
        self.dim_head = dim_head
        self.heads = heads
        inner_dim = dim_head * heads

        self.norm1 = nn.LayerNorm(dim)
        self.norm2 = nn.LayerNorm(dim)

        self.to_q = nn.Linear(dim, inner_dim, bias=False)
        self.to_kv = nn.Linear(dim, inner_dim * 2, bias=False)
        self.to_out = nn.Linear(inner_dim, dim, bias=False)

    def forward(self, x: torch.Tensor, latents: torch.Tensor) -> torch.Tensor:
        x = self.norm1(x)
        latents = self.norm2(latents)

        b, l, _ = latents.shape

        q = self.to_q(latents)
        kv_input = torch.cat((x, latents), dim=-2)
        k, v = self.to_kv(kv_input).chunk(2, dim=-1)

        q = _reshape_tensor(q, self.heads)
        k = _reshape_tensor(k, self.heads)
        v = _reshape_tensor(v, self.heads)

        scale = 1 / math.sqrt(math.sqrt(self.dim_head))
        weight = (q * scale) @ (k * scale).transpose(-2, -1)
        weight = torch.softmax(weight.float(), dim=-1).type(weight.dtype)
        out = weight @ v

        out = out.permute(0, 2, 1, 3).reshape(b, l, -1)
        return self.to_out(out)


class Resampler(nn.Module):
    """
    Compresses (B, N_patches, embedding_dim) -> (B, num_queries, output_dim)
    via depth cross-attention blocks with learned latent queries.
    """

    def __init__(
        self,
        dim: int = 768,
        depth: int = 4,
        dim_head: int = 96,
        heads: int = 8,
        num_queries: int = 8,
        embedding_dim: int = 768,
        output_dim: int = 768,
        ff_mult: int = 4,
    ):
        super().__init__()
        self.latents = nn.Parameter(torch.randn(1, num_queries, dim) / dim**0.5)
        self.proj_in = nn.Linear(embedding_dim, dim)
        self.proj_out = nn.Linear(dim, output_dim)
        self.norm_out = nn.LayerNorm(output_dim)

        self.layers = nn.ModuleList([])
        for _ in range(depth):
            self.layers.append(
                nn.ModuleList(
                    [
                        PerceiverAttention(dim=dim, dim_head=dim_head, heads=heads),
                        _feed_forward(dim=dim, mult=ff_mult),
                    ]
                )
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        latents = self.latents.repeat(x.size(0), 1, 1)
        x = self.proj_in(x)
        for attn, ff in self.layers:
            latents = attn(x, latents) + latents
            latents = ff(latents) + latents
        latents = self.proj_out(latents)
        return self.norm_out(latents)


class PropertyResamplerBank(nn.Module):
    """
    K independent Perceiver-Resamplers, one per property.

    Input:  {prop_name: (B, 256, 768)} for each property in `property_names`.
    Output: (B, K * num_queries, 768) — property tokens concatenated in the
            fixed order given by `property_names`.
    """

    def __init__(
        self,
        property_names: Iterable[str],
        dim: int = 768,
        depth: int = 4,
        heads: int = 8,
        num_queries: int = 8,
        ff_mult: int = 4,
    ):
        super().__init__()
        self.property_names: List[str] = list(property_names)
        assert len(self.property_names) > 0, "Need at least one property."
        self.num_queries = num_queries

        dim_head = dim // heads
        assert dim_head * heads == dim, f"dim ({dim}) must be divisible by heads ({heads})"

        self.resamplers = nn.ModuleDict(
            {
                prop: Resampler(
                    dim=dim,
                    depth=depth,
                    dim_head=dim_head,
                    heads=heads,
                    num_queries=num_queries,
                    embedding_dim=dim,
                    output_dim=dim,
                    ff_mult=ff_mult,
                )
                for prop in self.property_names
            }
        )

    @property
    def tokens_per_property(self) -> List[int]:
        return [self.num_queries] * len(self.property_names)

    @property
    def total_tokens(self) -> int:
        return self.num_queries * len(self.property_names)

    def forward(
        self,
        prop_feats: Dict[str, torch.Tensor],
        drop_mask: Optional[Dict[str, torch.Tensor]] = None,
    ) -> torch.Tensor:
        """
        drop_mask[p]: BoolTensor of shape (B,). True == drop this sample's
        contribution from property p. The mask is applied to the resampler
        OUTPUT (not the input), so dropped samples produce literally zero
        K/V in the downstream cross-attention — and gradients to that
        property's resampler / K/V projections from those samples are zero.
        Masking the input would instead route through the resampler's
        biases / LayerNorms and produce a non-zero "null token" that
        competes with the conditional path during training.
        """
        tokens: List[torch.Tensor] = []
        for p in self.property_names:
            t = self.resamplers[p](prop_feats[p])  # (B, Q, dim)
            if drop_mask is not None:
                keep = (~drop_mask[p]).to(t.dtype).view(-1, 1, 1)
                t = t * keep
            tokens.append(t)
        return torch.cat(tokens, dim=1)
