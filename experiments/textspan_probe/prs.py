"""TextSpan-style per-head decomposition for OpenCLIP ViT-H-14 (HF wrapper).

Decomposes the post-projection CLIP image embedding into per-(layer, head)
direct attention contributions, à la Gandelsman et al. 2024
(https://arxiv.org/abs/2310.05916). The contributions live in the same
1024-dim joint embedding space that text embeddings and IP-Adapter's
ImageProjModel see, so they can be (a) ranked against text directions to
identify "color heads" / "texture heads" / etc., and (b) fed straight into
IP-Adapter as a conditioning embedding.

Approximation: only direct attention paths are decomposed; MLP and embedding
contributions land in a single residual term. The final post_layernorm is
linearized as LN(x + e) - LN(x) ≈ (gamma / sigma_x) * (e - mean(e)), using
the std of the actual full residual at the CLS position. visual_projection
is exactly linear (bias=False) so it commutes with the sum.
"""
from typing import Tuple

import torch
import torch.nn as nn


class PRSDecomposer:
    """Hooks each CLIPAttention.out_proj to capture pre-out_proj activations
    at the CLS position, then computes per-head residual contributions and
    projects them through linearized LN + visual_projection.

    Usage:
        decomp = PRSDecomposer(image_encoder)         # HF CLIPVisionModelWithProjection
        contribs, full_embed = decomp(pixel_values)   # (L, H, B, D), (B, D)
        # full_embed is the actual IP-Adapter input.
        # Per-head contribs sum across (l,h) approximates full_embed up to MLP/bias.
    """

    def __init__(self, image_encoder: nn.Module):
        self.image_encoder = image_encoder
        self.vision_model = image_encoder.vision_model
        self.encoder_layers = self.vision_model.encoder.layers
        cfg = image_encoder.config
        self.num_layers = cfg.num_hidden_layers           # 32 for ViT-H
        self.num_heads = cfg.num_attention_heads          # 16
        self.hidden_dim = cfg.hidden_size                 # 1280
        self.head_dim = self.hidden_dim // self.num_heads # 80
        self.proj_dim = cfg.projection_dim                # 1024
        self._captured = {}
        self._hooks = []

    def _make_pre_hook(self, layer_idx: int):
        def pre_hook(module, args):
            # CLIPAttention.out_proj is nn.Linear; its input has shape
            # (B, seq, hidden_dim) where the channel dim is concat-of-heads.
            x = args[0] if args else None
            if x is None:
                return
            # Only need the CLS row; clone to detach from autograd.
            self._captured[layer_idx] = x[:, 0].detach().clone()
        return pre_hook

    def _install(self):
        for l, layer in enumerate(self.encoder_layers):
            h = layer.self_attn.out_proj.register_forward_pre_hook(
                self._make_pre_hook(l)
            )
            self._hooks.append(h)

    def _remove(self):
        for h in self._hooks:
            h.remove()
        self._hooks = []

    @torch.no_grad()
    def __call__(self, pixel_values: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.forward(pixel_values)

    @torch.no_grad()
    def forward(self, pixel_values: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Run image_encoder once with hooks, return per-head contribs + full embed.

        Returns:
            contribs:   (num_layers, num_heads, B, proj_dim)
            full_embed: (B, proj_dim) — the actual CLIP image embedding (IP-Adapter input).
        """
        self._captured.clear()
        self._install()
        try:
            outputs = self.image_encoder(pixel_values, output_hidden_states=False)
        finally:
            self._remove()

        full_embed = outputs.image_embeds                       # (B, proj_dim)
        last_hidden = outputs.last_hidden_state                 # (B, seq, hidden_dim)
        cls_residual = last_hidden[:, 0]                        # (B, hidden_dim)

        post_ln: nn.LayerNorm = self.vision_model.post_layernorm
        gamma = post_ln.weight                                  # (hidden_dim,)
        eps = post_ln.eps
        mu_full = cls_residual.mean(dim=-1, keepdim=True)       # (B, 1)
        var_full = cls_residual.var(dim=-1, unbiased=False, keepdim=True)
        sigma = torch.sqrt(var_full + eps)                      # (B, 1)
        scale = (gamma.view(1, -1) / sigma)                     # (B, hidden_dim)

        visual_proj: nn.Linear = self.image_encoder.visual_projection  # (proj_dim, hidden_dim), no bias
        W_proj = visual_proj.weight                             # (proj_dim, hidden_dim)

        B = pixel_values.shape[0]
        contribs = torch.empty(
            self.num_layers, self.num_heads, B, self.proj_dim,
            device=pixel_values.device, dtype=full_embed.dtype,
        )

        for l in range(self.num_layers):
            pre_out = self._captured[l]                                  # (B, hidden_dim)
            W_out = self.encoder_layers[l].self_attn.out_proj.weight     # (hidden_dim, hidden_dim)
            # nn.Linear: y = x @ W.T + b. Per-head h: contrib_h = x[h*d:(h+1)*d] @ W[:, h*d:(h+1)*d].T
            pre_per_head = pre_out.view(B, self.num_heads, self.head_dim)        # (B, H, head_dim)
            W_per_head = W_out.view(self.hidden_dim, self.num_heads, self.head_dim)  # (out, H, head_dim)
            # contrib_residual: (B, H, hidden_dim) — per-head additive contribution to cls_residual
            contrib_residual = torch.einsum("bhd,ohd->bho", pre_per_head, W_per_head).to(full_embed.dtype)

            # Linearize through post_layernorm at the perturbation level:
            #   delta_post_ln = (gamma / sigma_full) * (e - mean(e))
            eps_mean = contrib_residual.mean(dim=-1, keepdim=True)               # (B, H, 1)
            contrib_post_ln = scale.unsqueeze(1) * (contrib_residual - eps_mean) # (B, H, hidden_dim)

            # Apply visual_projection (linear, bias=False):
            contrib_proj = contrib_post_ln @ W_proj.T                            # (B, H, proj_dim)
            contribs[l] = contrib_proj.transpose(0, 1)                           # (H, B, proj_dim)

        return contribs, full_embed


def select_top_heads(
    contribs: torch.Tensor,             # (L, H, B, D)
    direction: torch.Tensor,            # (D,) unit-norm
    top_k: int = 5,
) -> list:
    """Rank (layer, head) pairs by mean cosine alignment of their per-image
    contribution with `direction`, return top-k as list of (layer, head)."""
    L, H, B, D = contribs.shape
    flat = contribs.reshape(L * H, B, D)                          # (L*H, B, D)
    flat_n = torch.nn.functional.normalize(flat, dim=-1)           # cosine numerator prep
    dir_n = torch.nn.functional.normalize(direction, dim=-1)       # (D,)
    cos = (flat_n * dir_n.view(1, 1, -1)).sum(dim=-1)              # (L*H, B)
    score = cos.mean(dim=-1)                                       # (L*H,) mean over images
    idx = torch.topk(score, k=top_k, largest=True).indices.tolist()
    return [(i // H, i % H) for i in idx], score


def head_subset_embed(
    contribs: torch.Tensor,             # (L, H, B, D)
    head_list: list,                    # [(l, h), ...]
    full_embed: torch.Tensor,           # (B, D), used for norm-matching
    norm_match: bool = True,
) -> torch.Tensor:
    """Sum the selected (layer, head) contributions per image. If norm_match,
    rescale the result to the per-image norm of full_embed (TextSpan trick:
    head contributions are low-norm relative to full embed; IP-Adapter's
    ImageProjModel was trained on full-norm inputs, so a single head's raw
    contribution is off-manifold)."""
    if not head_list:
        return torch.zeros_like(full_embed)
    sub = torch.stack([contribs[l, h] for (l, h) in head_list], dim=0)   # (K, B, D)
    summed = sub.sum(dim=0)                                              # (B, D)
    if norm_match:
        target_norm = full_embed.norm(dim=-1, keepdim=True)              # (B, 1)
        cur_norm = summed.norm(dim=-1, keepdim=True).clamp(min=1e-8)
        summed = summed * (target_norm / cur_norm)
    return summed
