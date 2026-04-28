"""
IP-Adapter Plus variant — Perceiver-Resampler over per-property token streams.

Each property's tensor is (B, T, 768) with T = 257 (CLS at idx 0 + 256 patches)
when using new shards, or 256 (patches only) for legacy shards. The Resampler
attends learned queries over the full T tokens and emits Q tokens per property.

Adapted from tencent-ailab/IP-Adapter (ip_adapter/resampler.py), Apache 2.0.
"""

import math
from typing import Dict, Iterable, List, Optional

import torch
import torch.nn as nn


def _feed_forward(dim: int, mult: int = 4) -> nn.Sequential:
    inner = int(dim * mult)
    return nn.Sequential(
        nn.LayerNorm(dim), nn.Linear(dim, inner, bias=False),
        nn.GELU(), nn.Linear(inner, dim, bias=False),
    )


def _reshape(x: torch.Tensor, heads: int) -> torch.Tensor:
    bs, length, _ = x.shape
    return x.view(bs, length, heads, -1).transpose(1, 2).reshape(bs, heads, length, -1)


class _PerceiverAttention(nn.Module):
    def __init__(self, *, dim: int, dim_head: int = 64, heads: int = 8):
        super().__init__()
        self.dim_head, self.heads = dim_head, heads
        inner = dim_head * heads
        self.norm1 = nn.LayerNorm(dim)
        self.norm2 = nn.LayerNorm(dim)
        self.to_q = nn.Linear(dim, inner, bias=False)
        self.to_kv = nn.Linear(dim, inner * 2, bias=False)
        self.to_out = nn.Linear(inner, dim, bias=False)

    def forward(self, x, latents):
        x = self.norm1(x)
        latents = self.norm2(latents)
        b, l, _ = latents.shape
        q = self.to_q(latents)
        k, v = self.to_kv(torch.cat((x, latents), dim=-2)).chunk(2, dim=-1)
        q, k, v = (_reshape(t, self.heads) for t in (q, k, v))
        scale = 1 / math.sqrt(math.sqrt(self.dim_head))
        w = torch.softmax(((q * scale) @ (k * scale).transpose(-2, -1)).float(), dim=-1).type(q.dtype)
        return self.to_out((w @ v).permute(0, 2, 1, 3).reshape(b, l, -1))


class Resampler(nn.Module):
    """Compresses (B, T, embed_dim) → (B, num_queries, output_dim)."""

    def __init__(self, dim=768, depth=4, dim_head=96, heads=8,
                 num_queries=4, embedding_dim=768, output_dim=768, ff_mult=4):
        super().__init__()
        self.latents = nn.Parameter(torch.randn(1, num_queries, dim) / dim ** 0.5)
        self.proj_in = nn.Linear(embedding_dim, dim)
        self.proj_out = nn.Linear(dim, output_dim)
        self.norm_out = nn.LayerNorm(output_dim)
        self.layers = nn.ModuleList([
            nn.ModuleList([
                _PerceiverAttention(dim=dim, dim_head=dim_head, heads=heads),
                _feed_forward(dim, ff_mult),
            ]) for _ in range(depth)
        ])

    def forward(self, x):
        latents = self.latents.repeat(x.size(0), 1, 1)
        x = self.proj_in(x)
        for attn, ff in self.layers:
            latents = attn(x, latents) + latents
            latents = ff(latents) + latents
        return self.norm_out(self.proj_out(latents))


class PropertyResamplerEncoder(nn.Module):
    """K independent Perceiver-Resamplers, one per property.

    Defaults match IP-Adapter Plus's SD v1.5 config faithfully:
        internal dim   = 1280
        heads          = 20
        dim_head       = 64    (20 * 64 = 1280 internal QKV)
        num_queries    = 16    (per property in our HD-decomposed setting)
        depth          = 4
        ff_mult        = 4
    The encoder reads property features at `embedding_dim` (768 for our M1
    output) and projects to `output_dim` (768 = SD v1.5 cross-attn dim).

    Input  : Dict[prop_name, Tensor(B, T, embedding_dim)]  (T = 256 or 257)
    Output : Tensor(B, K * num_queries, output_dim)
    """

    def __init__(
        self,
        property_names: Iterable[str],
        dim: int = 1280,
        depth: int = 4,
        heads: int = 20,
        dim_head: int = 64,
        num_queries: int = 16,
        embedding_dim: int = 768,
        output_dim: int = 768,
        ff_mult: int = 4,
    ):
        super().__init__()
        self.property_names: List[str] = list(property_names)
        self.num_queries = num_queries
        self.resamplers = nn.ModuleDict({
            p: Resampler(
                dim=dim, depth=depth, dim_head=dim_head, heads=heads,
                num_queries=num_queries,
                embedding_dim=embedding_dim, output_dim=output_dim,
                ff_mult=ff_mult,
            )
            for p in self.property_names
        })

    @property
    def tokens_per_property(self) -> List[int]:
        return [self.num_queries] * len(self.property_names)

    def forward(
        self,
        prop_feats: Dict[str, torch.Tensor],
        drop_mask: Optional[Dict[str, torch.Tensor]] = None,
    ) -> torch.Tensor:
        """
        drop_mask[p]: BoolTensor(B,). True == zero this sample's contribution
        from property p AT THE RESAMPLER OUTPUT. With bias=False to_k_ip /
        to_v_ip, that property's cross-attn residual becomes exactly 0 for
        masked samples — equivalent to setting that adapter's scale=0 for
        them. Masking the input would leak through Resampler's biases and
        LayerNorm, producing a non-zero "null token".
        """
        tokens: List[torch.Tensor] = []
        for p in self.property_names:
            t = self.resamplers[p](prop_feats[p])             # (B, Q, dim)
            if drop_mask is not None:
                keep = (~drop_mask[p].to(t.device)).to(t.dtype).view(-1, 1, 1)
                t = t * keep
            tokens.append(t)
        return torch.cat(tokens, dim=1)


def build_encoder(model_cfg) -> PropertyResamplerEncoder:
    return PropertyResamplerEncoder(
        property_names=model_cfg["property_names"],
        dim=model_cfg.get("resampler_dim", 1280),
        depth=model_cfg.get("resampler_depth", 4),
        heads=model_cfg.get("resampler_heads", 20),
        dim_head=model_cfg.get("resampler_dim_head", 64),
        num_queries=model_cfg.get("num_queries", 16),
        embedding_dim=model_cfg.get("embedding_dim", 768),
        output_dim=model_cfg.get("output_dim", 768),
        ff_mult=model_cfg.get("resampler_ff_mult", 4),
    )
