"""
Model factory — config-driven dispatch over model variants.

Usage:
    adapter, num_tokens_per_prop = build_model(unet, cfg)

cfg["model"]["type"] selects the variant:
    "ip_adapter_plus"  -> Perceiver-Resampler over property tokens (CLS+patches)
    "paper_baseline"   -> per-property MLP over the CLS token only
"""

from typing import List, Tuple

from .common import HDIPAdapter, install_hd_adapter
from . import ip_adapter_plus, paper_baseline


_VARIANT_BUILDERS = {
    "ip_adapter_plus": ip_adapter_plus.build_encoder,
    "paper_baseline":  paper_baseline.build_encoder,
}


def build_model(unet, cfg) -> Tuple[HDIPAdapter, List[int]]:
    model_cfg = cfg["model"]
    variant = model_cfg["type"]
    if variant not in _VARIANT_BUILDERS:
        raise ValueError(
            f"Unknown model.type {variant!r}. "
            f"Available: {sorted(_VARIANT_BUILDERS)}"
        )
    encoder = _VARIANT_BUILDERS[variant](model_cfg)
    num_tokens_per_prop = encoder.tokens_per_property
    adapter_modules = install_hd_adapter(
        unet,
        property_names=model_cfg["property_names"],
        num_tokens_per_prop=num_tokens_per_prop,
        scale=model_cfg.get("scale", 1.0),
        warm_start=model_cfg.get("warm_start", True),
    )
    adapter = HDIPAdapter(unet=unet, encoder=encoder, adapter_modules=adapter_modules)
    return adapter, num_tokens_per_prop


__all__ = ["build_model", "HDIPAdapter", "install_hd_adapter"]
