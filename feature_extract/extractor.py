"""
Paper-faithful per-source-token contribution extractor for CLIP-ViT.

Implements c_{i,l,h} from Gandelsman et al. 2024 Eq. 5–6:

    [MSA^l(Z^{l-1})]_cls = sum_h sum_i alpha_{CLS,i}^{l,h} W_VO^{l,h} z_i^{l-1}
    c_{i,l,h}             = P · alpha_{CLS,i}^{l,h} W_VO^{l,h} z_i^{l-1}

where
    i indexes the SOURCE token CLS attended to (0 = CLS itself, 1..N = patches),
    l indexes layer, h indexes head,
    W_VO = W_O · W_V (value-then-output, sliced per head),
    P   = visual.proj (CLIP's d -> d' projection into shared text-image space),
    alpha is the attention weight from CLS (query) to source token i for head h.

For ViT-L/14 at 224x224: L=24 layers, H=16 heads, d=1024, d'=768, S=257.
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
    output_dtype: torch.dtype = torch.float16
    device: str = "cuda"


class CLSContributionExtractor(nn.Module):
    """Computes c_{i,l,h}: per-source-token, per-head, per-layer contribution
    to the CLS token's final embedding, projected to shared CLIP space.
    """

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

        # Visual projection P: (d, d') = (1024, 768) for ViT-L/14
        self.visual_proj = self.visual.proj.detach()
        self.embed_dim_shared = self.visual_proj.shape[1]

        self._ln_inputs = {}
        self._hooks = []

    def _register_hooks(self):
        self._remove_hooks()
        self._ln_inputs = {}
        for layer_idx in self.target_layers:
            block = self.visual.transformer.resblocks[layer_idx]
            hook = block.ln_1.register_forward_hook(self._make_ln1_hook(layer_idx))
            self._hooks.append(hook)

    def _remove_hooks(self):
        for h in self._hooks:
            h.remove()
        self._hooks = []
        self._ln_inputs = {}

    def _make_ln1_hook(self, layer_idx: int):
        def hook(_module, _input_args, output):
            self._ln_inputs[layer_idx] = output.detach()
        return hook

    @torch.no_grad()
    def _c_ilh_one_layer(self, layer_idx: int, x_ln: torch.Tensor) -> torch.Tensor:
        """
        Compute c_{i,l,h} for one layer.

        Args:
            x_ln: (B, S, d) output of ln_1 at this layer (input to MHSA)

        Returns:
            (B, H, S, d') — paper's c_{i,l,h} in shared CLIP space.
            Index i=0 is CLS source; i=1..N are patch sources.
        """
        attn = self.visual.transformer.resblocks[layer_idx].attn

        if not self.batch_first:
            x_ln = x_ln.transpose(0, 1)
        B, S, E = x_ln.shape
        H = self.num_heads
        hd = self.head_dim

        # Q, K, V via in_proj_weight
        qkv = F.linear(x_ln, attn.in_proj_weight, attn.in_proj_bias)
        q, k, v = qkv.chunk(3, dim=-1)
        q = q.view(B, S, H, hd).permute(0, 2, 1, 3)  # (B, H, S, hd)
        k = k.view(B, S, H, hd).permute(0, 2, 1, 3)
        v = v.view(B, S, H, hd).permute(0, 2, 1, 3)

        # alpha_{CLS, i}^{l, h}: attention weights from CLS query to all source tokens
        scale = hd ** -0.5
        q_cls = q[:, :, 0:1, :]                                  # (B, H, 1, hd)
        attn_logits = torch.matmul(q_cls, k.transpose(-2, -1)) * scale
        alpha = torch.softmax(attn_logits, dim=-1).squeeze(2)   # (B, H, S)

        # alpha-weighted values per (B, H, S, hd)
        v_weighted = alpha.unsqueeze(-1) * v                    # (B, H, S, hd)

        # Apply W_O per head: out[B, h, i, :] = v_weighted[B, h, i] @ W_O_h.T
        # NOTE on bias: out_proj has a single bias added once to the summed
        # MHSA output. Distributing it across (h, i) is ill-defined; the paper
        # treats c_{i,l,h} as bias-free. We follow that convention.
        W_out = attn.out_proj.weight.view(E, H, hd)             # (E, H, hd)
        contrib = torch.empty(
            B, H, S, E, device=x_ln.device, dtype=x_ln.dtype
        )
        for h in range(H):
            contrib[:, h] = v_weighted[:, h] @ W_out[:, h].T    # (B, S, E)

        # Project to shared CLIP space: c_{i,l,h} = P · contrib
        proj = self.visual_proj.to(device=contrib.device, dtype=contrib.dtype)
        c_ilh = contrib @ proj                                   # (B, H, S, d')
        return c_ilh

    @torch.no_grad()
    def extract_c_ilh(self, images: torch.Tensor) -> dict:
        """
        Extract c_{i,l,h} for every target layer.

        Args:
            images: (B, 3, 224, 224) preprocessed images

        Returns:
            dict[str, Tensor]: "layer_{l}" -> (B, H, S=257, 768)
            in the configured output_dtype. Index i=0 is CLS source;
            i=1..256 are patch sources flattened row-major from a 16x16 grid.
        """
        device = self.config.device
        images = images.to(device)
        self.visual = self.visual.to(device)
        self._register_hooks()

        x = self.visual._embeds(images)
        for block in self.visual.transformer.resblocks:
            x = block(x)

        results = {}
        for layer_idx in self.target_layers:
            ln_out = self._ln_inputs[layer_idx]
            c_ilh = self._c_ilh_one_layer(layer_idx, ln_out)
            results[f"layer_{layer_idx}"] = c_ilh.to(self.config.output_dtype)

        self._remove_hooks()
        return results

    @torch.no_grad()
    def extract_c_head(self, images: torch.Tensor) -> dict:
        """
        Extract c_head^{l,h} = sum_i c_{i,l,h} per layer.

        This is the signal TextSpan operates on (one 768-d vector per
        image, per (layer, head)).

        Returns:
            dict[str, Tensor]: "layer_{l}" -> (B, H, 768)
        """
        c_ilh = self.extract_c_ilh(images)
        return {k: v.sum(dim=2) for k, v in c_ilh.items()}

    def get_preprocess(self):
        return self.preprocess
