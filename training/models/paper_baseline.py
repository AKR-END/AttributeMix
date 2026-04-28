"""
Paper-baseline variant — vanilla IP-Adapter (Ye et al. 2023) generalized to
the head-decomposed setting.

For each property p:
  1) Pick the CLS token at index 0 of the (B, 257, 768) tensor → (B, 768).
  2) Apply Linear(768 → num_queries * 768) + LayerNorm.
  3) Reshape to (B, num_queries, 768).

Concat the K outputs to get (B, K * num_queries, 768). No resampler, no
patches — just a small MLP over the per-property CLS token.

This matches the paper's "Linear projection of pooled CLS to N tokens",
extended to K=4 property streams.
"""

from typing import Dict, Iterable, List, Optional

import torch
import torch.nn as nn


class PerPropertyCLSEncoder(nn.Module):
    """Per-property MLP over each property's CLS token at index 0."""

    def __init__(self, property_names: Iterable[str], dim: int = 768,
                 num_queries: int = 4, hidden_mult: int = 0):
        """
        hidden_mult > 0  → 2-layer MLP (Linear -> GELU -> Linear) with hidden
                            size dim * hidden_mult.
        hidden_mult == 0 → 1-layer Linear (matches the paper's recipe).
        """
        super().__init__()
        self.property_names: List[str] = list(property_names)
        self.num_queries = num_queries
        self.dim = dim
        self.hidden_mult = hidden_mult

        out_dim = dim * num_queries
        self.projections = nn.ModuleDict()
        for p in self.property_names:
            if hidden_mult > 0:
                hidden = dim * hidden_mult
                self.projections[p] = nn.Sequential(
                    nn.Linear(dim, hidden),
                    nn.GELU(),
                    nn.Linear(hidden, out_dim),
                )
            else:
                self.projections[p] = nn.Linear(dim, out_dim)
        self.norms = nn.ModuleDict({p: nn.LayerNorm(dim) for p in self.property_names})

    @property
    def tokens_per_property(self) -> List[int]:
        return [self.num_queries] * len(self.property_names)

    def forward(
        self,
        prop_feats: Dict[str, torch.Tensor],
        drop_mask: Optional[Dict[str, torch.Tensor]] = None,
    ) -> torch.Tensor:
        """drop_mask[p]: BoolTensor(B,). See PropertyResamplerEncoder.forward
        for the rationale; same semantics here (mask applied at the MLP
        output post-LayerNorm)."""
        tokens = []
        for p in self.property_names:
            cls = prop_feats[p][:, 0]                           # (B, dim)
            t = self.projections[p](cls)                        # (B, Q*dim)
            t = t.view(-1, self.num_queries, self.dim)          # (B, Q, dim)
            t = self.norms[p](t)
            if drop_mask is not None:
                keep = (~drop_mask[p].to(t.device)).to(t.dtype).view(-1, 1, 1)
                t = t * keep
            tokens.append(t)
        return torch.cat(tokens, dim=1)                          # (B, K*Q, dim)


def build_encoder(model_cfg) -> PerPropertyCLSEncoder:
    return PerPropertyCLSEncoder(
        property_names=model_cfg["property_names"],
        dim=model_cfg.get("dim", 768),
        num_queries=model_cfg.get("num_queries", 4),
        hidden_mult=model_cfg.get("mlp_hidden_mult", 0),
    )
