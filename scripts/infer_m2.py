"""
Inference with a trained HD-CLIP-Gen M2 adapter.

Supports property mixing per M2_INPUT §9: pass any combination of
feature-map tensors (one per property), possibly from different source images.

Basic usage:

    python scripts/infer_m2.py \
        --config configs/train_m2.yaml \
        --ckpt /ssd_scratch/eshaansharma/checkpoints/m2/checkpoint-50000/adapter.pt \
        --prompt "a photo of a cat" \
        --shape-source  shard_path.pt:42 \
        --color-source  shard_path.pt:17 \
        --texture-source shard_path.pt:17 \
        --scene-source  shard_path.pt:42 \
        --out out.png

Each --<prop>-source is "<shard_path>:<local_idx>". If a property is
omitted, that stream is zeroed (effectively removed from conditioning).
"""

import argparse
import sys
from pathlib import Path

import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from diffusers import AutoencoderKL, StableDiffusionPipeline, UNet2DConditionModel, DDIMScheduler
from transformers import CLIPTextModel, CLIPTokenizer

from src.m2.hd_ip_adapter import HDIPAdapter, install_hd_adapter
from src.m2.resampler import PropertyResamplerBank


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--config", type=str, required=True)
    p.add_argument("--ckpt", type=str, required=True)
    p.add_argument("--prompt", type=str, default="")
    p.add_argument("--negative-prompt", type=str, default="")
    p.add_argument("--shape-source", type=str, default=None)
    p.add_argument("--color-source", type=str, default=None)
    p.add_argument("--texture-source", type=str, default=None)
    p.add_argument("--scene-source", type=str, default=None)
    p.add_argument("--guidance-scale", type=float, default=7.5)
    p.add_argument("--num-inference-steps", type=int, default=30)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out", type=str, default="out.png")
    p.add_argument("--scale", type=float, default=1.0,
                   help="Uniform adapter scale at inference (per-property overrides via --prop-scale).")
    p.add_argument("--prop-scale", nargs="*", default=None,
                   help="Per-property scales, e.g. --prop-scale shape=1.0 color=0.5")
    return p.parse_args()


def load_feat(src, property_name, fallback_shape=(256, 768)):
    if src is None:
        return torch.zeros(fallback_shape)
    path, idx = src.rsplit(":", 1)
    shard = torch.load(path, map_location="cpu", weights_only=False)
    return shard[property_name][int(idx)].float().clone()


def parse_prop_scale(tokens):
    if not tokens:
        return None
    out = {}
    for t in tokens:
        k, v = t.split("=")
        out[k.strip()] = float(v)
    return out


def main():
    args = parse_args()
    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32

    property_names = cfg["adapter"]["property_names"]
    num_queries = cfg["adapter"]["num_queries"]
    num_tokens_per_prop = [num_queries] * len(property_names)

    base = cfg["pretrained"]["base_model"]
    pipe = StableDiffusionPipeline.from_pretrained(
        base,
        torch_dtype=dtype,
        safety_checker=None,
        requires_safety_checker=False,
    ).to(device)
    pipe.scheduler = DDIMScheduler.from_config(pipe.scheduler.config)

    unet = pipe.unet
    resampler_bank = PropertyResamplerBank(
        property_names=property_names,
        dim=unet.config.cross_attention_dim,
        depth=cfg["adapter"]["resampler_depth"],
        heads=cfg["adapter"]["resampler_heads"],
        num_queries=num_queries,
        ff_mult=cfg["adapter"]["resampler_ff_mult"],
    ).to(device, dtype=dtype)

    adapter_modules = install_hd_adapter(
        unet,
        property_names=property_names,
        num_tokens_per_prop=num_tokens_per_prop,
        scale=args.scale,
        warm_start=False,  # checkpoint overrides
    )
    for m in adapter_modules:
        m.to(device, dtype=dtype)

    adapter = HDIPAdapter(unet=unet, resampler_bank=resampler_bank, adapter_modules=adapter_modules)
    sd = torch.load(args.ckpt, map_location="cpu")
    adapter.load_state_dict_for_save(sd, strict=True)
    adapter.to(device, dtype=dtype)
    adapter.eval()

    # Per-property scale overrides
    prop_scales = parse_prop_scale(args.prop_scale)
    if prop_scales:
        for m in adapter_modules:
            for k, v in prop_scales.items():
                m.set_scale(v, property_name=k)

    # Load conditioning features
    sources = {
        "shape": args.shape_source,
        "color": args.color_source,
        "texture": args.texture_source,
        "scene": args.scene_source,
    }
    prop_feats = {p: load_feat(sources.get(p), p).unsqueeze(0).to(device, dtype=dtype) for p in property_names}
    with torch.no_grad():
        prop_tokens = adapter.encode_prop(prop_feats)
        neg_prop_tokens = torch.zeros_like(prop_tokens)

    # Build text embeds (pipe handles positive + negative)
    with torch.no_grad():
        text_inputs = pipe.tokenizer(
            args.prompt, padding="max_length", max_length=pipe.tokenizer.model_max_length,
            truncation=True, return_tensors="pt",
        ).to(device)
        pos_text = pipe.text_encoder(text_inputs.input_ids)[0]
        neg_inputs = pipe.tokenizer(
            args.negative_prompt, padding="max_length", max_length=pipe.tokenizer.model_max_length,
            truncation=True, return_tensors="pt",
        ).to(device)
        neg_text = pipe.text_encoder(neg_inputs.input_ids)[0]

    pos_cond = torch.cat([pos_text, prop_tokens], dim=1)
    neg_cond = torch.cat([neg_text, neg_prop_tokens], dim=1)
    prompt_embeds = torch.cat([neg_cond, pos_cond], dim=0)

    generator = torch.Generator(device=device).manual_seed(args.seed)
    image = pipe(
        prompt_embeds=prompt_embeds.chunk(2, dim=0)[1],
        negative_prompt_embeds=prompt_embeds.chunk(2, dim=0)[0],
        guidance_scale=args.guidance_scale,
        num_inference_steps=args.num_inference_steps,
        generator=generator,
    ).images[0]

    image.save(args.out)
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
