"""
CLIP-ViT Head-Level Spatial Feature Extractor.

Extracts per-head residual contributions from CLIP-ViT transformer blocks.
Following Gandelsman et al. 2024, the CLIP image representation decomposes as:
    CLIP(I) = sum_l sum_h sum_i C_{i,l,h}
where i=patch, l=layer, h=head.

We hook into ln_1 to capture the attention input, then manually decompose
the multi-head attention into per-head contributions through out_proj.

Note: OpenCLIP ViT-L/14 uses batch_first=True, so tensors flow as (B, S, E).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import open_clip
from dataclasses import dataclass


@dataclass
class ExtractionConfig:
    model_name: str = "ViT-L-14"
    pretrained: str = "openai"
    num_last_layers: int = 4
    include_cls: bool = False
    output_dtype: torch.dtype = torch.float16
    device: str = "cuda"


class CLIPHeadExtractor(nn.Module):
    """Extracts per-head, per-patch residual contributions from CLIP-ViT."""

    def __init__(self, config: ExtractionConfig):
        super().__init__()
        self.config = config

        model, _, self.preprocess = open_clip.create_model_and_transforms(
            config.model_name, pretrained=config.pretrained
        )
        self.visual = model.visual
        self.visual.eval()
        for p in self.visual.parameters():
            p.requires_grad_(False)

        self.num_layers = len(self.visual.transformer.resblocks)
        block0 = self.visual.transformer.resblocks[0]
        self.num_heads = block0.attn.num_heads
        self.embed_dim = block0.attn.embed_dim
        self.head_dim = self.embed_dim // self.num_heads
        self.batch_first = block0.attn.batch_first

        self.target_layers = list(
            range(self.num_layers - config.num_last_layers, self.num_layers)
        )

        self._ln_inputs = {}
        self._hooks = []

    def _register_hooks(self):
        self._remove_hooks()
        self._ln_inputs = {}

        for layer_idx in self.target_layers:
            block = self.visual.transformer.resblocks[layer_idx]
            hook = block.ln_1.register_forward_hook(
                self._make_ln1_hook(layer_idx)
            )
            self._hooks.append(hook)

    def _remove_hooks(self):
        for h in self._hooks:
            h.remove()
        self._hooks = []
        self._ln_inputs = {}

    def _make_ln1_hook(self, layer_idx: int):
        def hook(module, input_args, output):
            self._ln_inputs[layer_idx] = output.detach()
        return hook

    @torch.no_grad()
    def _decompose_attn_per_head(self, layer_idx: int, x_ln: torch.Tensor):
        """
        Decompose attention into per-head contributions to the residual stream.

        Args:
            x_ln: (B, S, E) output of ln_1, input to self-attention
                  (batch_first format matching OpenCLIP's MHA)

        Returns:
            (B, H, S, E) — each head's contribution after out_proj
        """
        attn = self.visual.transformer.resblocks[layer_idx].attn

        if self.batch_first:
            # MHA with batch_first=True expects (B, S, E)
            B, S, E = x_ln.shape
        else:
            S, B, E = x_ln.shape
            x_ln = x_ln.transpose(0, 1)  # -> (B, S, E)

        H = self.num_heads
        hd = self.head_dim

        # QKV projection: in_proj_weight is (3E, E), in_proj_bias is (3E,)
        qkv = F.linear(x_ln, attn.in_proj_weight, attn.in_proj_bias)
        q, k, v = qkv.chunk(3, dim=-1)  # each (B, S, E)

        # Reshape to multi-head: (B, S, E) -> (B, H, S, hd)
        q = q.view(B, S, H, hd).permute(0, 2, 1, 3)
        k = k.view(B, S, H, hd).permute(0, 2, 1, 3)
        v = v.view(B, S, H, hd).permute(0, 2, 1, 3)

        # Scaled dot-product attention per head
        scale = hd ** -0.5
        attn_weights = torch.softmax(
            torch.matmul(q, k.transpose(-2, -1)) * scale, dim=-1
        )
        head_values = torch.matmul(attn_weights, v)  # (B, H, S, hd)

        # Apply out_proj per-head to get each head's contribution to the residual
        # out_proj.weight: (E, E), sliced by head columns
        W_out = attn.out_proj.weight  # (E, E)
        b_out = attn.out_proj.bias    # (E,)

        # Vectorized via einsum: for each head h,
        #   contrib_h = head_values[:, h] @ W_out[:, h*hd:(h+1)*hd].T
        # Reshape W_out to (E, H, hd), then einsum
        # Per-head projection. The einsum 'bshd,ehd->bshe' materializes a
        # large temporary on small cards; looping over heads keeps peak
        # memory close to just the final (B, H, S, E) output.
        W_out_heads = W_out.view(E, H, hd)  # (E, H, hd)
        per_head = torch.empty(
            B, H, S, E, device=head_values.device, dtype=head_values.dtype
        )
        for h in range(H):
            # head_values[:, h]: (B, S, hd); W_out_heads[:, h]: (E, hd)
            per_head[:, h] = head_values[:, h] @ W_out_heads[:, h].T

        # Add bias once (to head 0 by convention)
        per_head[:, 0] = per_head[:, 0] + b_out

        return per_head

    @torch.no_grad()
    def extract(self, images: torch.Tensor) -> dict:
        """
        Extract per-head spatial features from images.

        Args:
            images: (B, 3, 224, 224) preprocessed images

        Returns:
            dict with key per target layer:
                "layer_{idx}": Tensor (B, num_heads, num_patches, embed_dim)
        """
        images = images.to(self.config.device)
        self.visual = self.visual.to(self.config.device)

        self._register_hooks()

        # Use the model's own embedding + transformer forward
        x = self.visual._embeds(images)  # (B, S, E)

        # Forward through all blocks (hooks fire on target layers)
        for block in self.visual.transformer.resblocks:
            x = block(x)

        # Decompose using captured ln_1 outputs
        results = {}
        for layer_idx in self.target_layers:
            ln_out = self._ln_inputs[layer_idx]  # (B, S, E)
            per_head = self._decompose_attn_per_head(layer_idx, ln_out)

            if not self.config.include_cls:
                per_head = per_head[:, :, 1:, :]  # drop CLS (index 0)

            results[f"layer_{layer_idx}"] = per_head.to(self.config.output_dtype)

        self._remove_hooks()
        return results

    @torch.no_grad()
    def extract_stacked(self, images: torch.Tensor) -> torch.Tensor:
        """
        Extract and stack all target layers.

        Returns:
            Tensor (B, num_target_layers, num_heads, num_patches, embed_dim)
        """
        results = self.extract(images)
        layers = [results[f"layer_{i}"] for i in self.target_layers]
        return torch.stack(layers, dim=1)

    def get_preprocess(self):
        return self.preprocess
