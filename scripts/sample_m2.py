"""
Qualitative inference for an M2 adapter checkpoint.

Loads a saved `adapter.pt` + frozen SD v1.5, picks a sample's (prop_feats, caption)
out of a feature shard, runs DDIM sampling with classifier-free guidance on both
the text and the property stack, and writes a PNG.

Usage:
    python scripts/sample_m2.py \
        --checkpoint /ssd_scratch/eshaansharma/checkpoints/m2/checkpoint-2500/adapter.pt \
        --shard /ssd_scratch/akr/features/shard_00_00000.pt \
        --idx 0 \
        --out sample.png
"""

import argparse
import sys
from pathlib import Path

import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from diffusers import AutoencoderKL, DDIMScheduler, UNet2DConditionModel
from transformers import CLIPTextModel, CLIPTokenizer

from src.m2.hd_ip_adapter import HDIPAdapter, install_hd_adapter
from src.m2.resampler import PropertyResamplerBank


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", type=str, required=True, help="adapter.pt path")
    p.add_argument("--shard", type=str, required=True, help="feature shard .pt")
    p.add_argument("--idx", type=int, default=0, help="row within shard")
    p.add_argument("--caption", type=str, default=None,
                   help="override caption (else empty string)")
    p.add_argument("--base", type=str, default="runwayml/stable-diffusion-v1-5")
    p.add_argument("--property_names", type=str, nargs="+",
                   default=["shape", "color", "texture", "scene"])
    p.add_argument("--num_queries", type=int, default=8)
    p.add_argument("--resampler_depth", type=int, default=4)
    p.add_argument("--resampler_heads", type=int, default=8)
    p.add_argument("--resampler_ff_mult", type=int, default=4)
    p.add_argument("--scale", type=float, default=1.0)
    p.add_argument("--steps", type=int, default=30)
    p.add_argument("--guidance", type=float, default=7.5)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", type=str, required=True)
    p.add_argument("--device", type=str, default="cuda")
    return p.parse_args()


@torch.no_grad()
def main():
    args = parse_args()
    device = torch.device(args.device)
    dtype = torch.float16

    tokenizer = CLIPTokenizer.from_pretrained(args.base, subfolder="tokenizer")
    text_encoder = CLIPTextModel.from_pretrained(args.base, subfolder="text_encoder").to(device, dtype=dtype)
    vae = AutoencoderKL.from_pretrained(args.base, subfolder="vae").to(device, dtype=dtype)
    unet = UNet2DConditionModel.from_pretrained(args.base, subfolder="unet").to(device, dtype=dtype)
    scheduler = DDIMScheduler.from_pretrained(args.base, subfolder="scheduler")
    scheduler.set_timesteps(args.steps, device=device)

    text_encoder.eval(); vae.eval(); unet.eval()
    text_encoder.requires_grad_(False); vae.requires_grad_(False); unet.requires_grad_(False)

    num_tokens_per_prop = [args.num_queries] * len(args.property_names)
    resampler_bank = PropertyResamplerBank(
        property_names=args.property_names,
        dim=unet.config.cross_attention_dim,
        depth=args.resampler_depth,
        heads=args.resampler_heads,
        num_queries=args.num_queries,
        ff_mult=args.resampler_ff_mult,
    )
    adapter_modules = install_hd_adapter(
        unet,
        property_names=args.property_names,
        num_tokens_per_prop=num_tokens_per_prop,
        scale=args.scale,
        warm_start=False,
    )
    adapter = HDIPAdapter(unet=unet, resampler_bank=resampler_bank, adapter_modules=adapter_modules)

    sd = torch.load(args.checkpoint, map_location="cpu")
    adapter.load_state_dict_for_save(sd, strict=True)
    adapter.to(device, dtype=dtype)
    adapter.eval()

    shard = torch.load(args.shard, map_location="cpu", weights_only=False)
    prop_feats = {
        p: shard[p][args.idx].unsqueeze(0).to(device, dtype=dtype) for p in args.property_names
    }
    caption = args.caption if args.caption is not None else ""
    print(f"Sample key: {shard.get('keys', [''])[args.idx]}")
    print(f"Caption:    {caption!r}")

    tok_cond = tokenizer([caption], padding="max_length", truncation=True,
                         max_length=tokenizer.model_max_length, return_tensors="pt").to(device)
    tok_uncond = tokenizer([""], padding="max_length", truncation=True,
                           max_length=tokenizer.model_max_length, return_tensors="pt").to(device)
    text_cond = text_encoder(tok_cond.input_ids, attention_mask=tok_cond.attention_mask)[0]
    text_uncond = text_encoder(tok_uncond.input_ids, attention_mask=tok_uncond.attention_mask)[0]

    prop_tokens_cond = adapter.encode_prop(prop_feats)
    prop_tokens_uncond = torch.zeros_like(prop_tokens_cond)

    cond = torch.cat([text_cond, prop_tokens_cond], dim=1)
    uncond = torch.cat([text_uncond, prop_tokens_uncond], dim=1)
    encoder_hidden_states = torch.cat([uncond, cond], dim=0)

    generator = torch.Generator(device=device).manual_seed(args.seed)
    latents = torch.randn((1, 4, 64, 64), generator=generator, device=device, dtype=dtype)
    latents = latents * scheduler.init_noise_sigma

    for t in scheduler.timesteps:
        latent_in = torch.cat([latents, latents], dim=0)
        latent_in = scheduler.scale_model_input(latent_in, t)
        noise_pred = unet(latent_in, t, encoder_hidden_states=encoder_hidden_states).sample
        noise_uncond, noise_cond = noise_pred.chunk(2, dim=0)
        noise_pred = noise_uncond + args.guidance * (noise_cond - noise_uncond)
        latents = scheduler.step(noise_pred, t, latents).prev_sample

    latents = latents / 0.18215
    image = vae.decode(latents.to(dtype=dtype)).sample
    image = (image.float() / 2 + 0.5).clamp(0, 1)
    image = (image[0].permute(1, 2, 0).cpu().numpy() * 255).round().astype("uint8")
    Image.fromarray(image).save(args.out)
    print(f"-> wrote {args.out}")


if __name__ == "__main__":
    main()
