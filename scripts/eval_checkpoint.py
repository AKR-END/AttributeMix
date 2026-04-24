"""
Per-checkpoint qualitative eval for M2.

For one (shard, idx, caption) triple, renders 6 samples on a shared latent seed:

    none  | shape-only | color-only | texture-only | scene-only | all-props

and writes:

    <out_dir>/grid.png          — 6-panel strip (512×3072 px)
    <out_dir>/individual/*.png  — the six panels separately

Also updates the symlink <symlink_path> -> <out_dir>/grid.png so a single
file always points at the latest eval.

Usage:
    python scripts/eval_checkpoint.py \
        --checkpoint /ssd_scratch/eshaansharma/checkpoints/m2/checkpoint-2500/adapter.pt \
        --shard     /ssd_scratch/akr/features/shard_00_00000.pt \
        --idx 0 \
        --caption   "a scenic mountain landscape at sunset" \
        --out_dir   /ssd_scratch/eshaansharma/eval/checkpoint-2500 \
        --symlink   /ssd_scratch/eshaansharma/eval/latest_grid.png
"""

import argparse
import os
import sys
from pathlib import Path

import torch
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from diffusers import AutoencoderKL, DDIMScheduler, UNet2DConditionModel
from transformers import CLIPTextModel, CLIPTokenizer

from src.m2.hd_ip_adapter import HDIPAdapter, install_hd_adapter
from src.m2.resampler import PropertyResamplerBank


PROPERTY_NAMES = ["shape", "color", "texture", "scene"]
# vanilla  — UNet with original attn processors (no adapter at all)
# none     — trained adapter installed; property inputs zeroed
# <prop>   — trained adapter; only that property's feats active
# all      — trained adapter; every property active
VARIANTS = ["vanilla", "none"] + PROPERTY_NAMES + ["all"]


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", type=str, required=True)
    p.add_argument("--shard", type=str, required=True)
    p.add_argument("--idx", type=int, default=0)
    p.add_argument("--caption", type=str, default="")
    p.add_argument("--out_dir", type=str, required=True)
    p.add_argument("--symlink", type=str, default=None,
                   help="symlink updated to point at the grid PNG of this run")
    p.add_argument("--base", type=str, default="runwayml/stable-diffusion-v1-5")
    p.add_argument("--num_queries", type=int, default=8)
    p.add_argument("--resampler_depth", type=int, default=4)
    p.add_argument("--resampler_heads", type=int, default=8)
    p.add_argument("--resampler_ff_mult", type=int, default=4)
    p.add_argument("--scale", type=float, default=1.0)
    p.add_argument("--steps", type=int, default=30)
    p.add_argument("--guidance", type=float, default=7.5)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", type=str, default="cuda")
    return p.parse_args()


def _caption_uncond(tokenizer, text_encoder, device):
    toks = tokenizer([""], padding="max_length", truncation=True,
                     max_length=tokenizer.model_max_length, return_tensors="pt").to(device)
    return text_encoder(toks.input_ids, attention_mask=toks.attention_mask)[0]


def _caption_cond(tokenizer, text_encoder, caption, device):
    toks = tokenizer([caption], padding="max_length", truncation=True,
                     max_length=tokenizer.model_max_length, return_tensors="pt").to(device)
    return text_encoder(toks.input_ids, attention_mask=toks.attention_mask)[0]


def _mask_prop_feats(prop_feats_full, keep):
    """Return a new dict: keep only the props in `keep`; zero the others."""
    out = {}
    for k, v in prop_feats_full.items():
        if k in keep:
            out[k] = v
        else:
            out[k] = torch.zeros_like(v)
    return out


@torch.no_grad()
def generate(
    adapter, unet, scheduler, tokenizer, text_encoder,
    prop_feats, text_cond, text_uncond, *,
    steps, guidance, seed, device, dtype,
):
    scheduler.set_timesteps(steps, device=device)

    prop_tokens_cond = adapter.encode_prop(prop_feats)
    prop_tokens_uncond = torch.zeros_like(prop_tokens_cond)
    cond = torch.cat([text_cond, prop_tokens_cond], dim=1)
    uncond = torch.cat([text_uncond, prop_tokens_uncond], dim=1)
    encoder_hidden_states = torch.cat([uncond, cond], dim=0)

    generator = torch.Generator(device=device).manual_seed(seed)
    latents = torch.randn((1, 4, 64, 64), generator=generator, device=device, dtype=dtype)
    latents = latents * scheduler.init_noise_sigma

    for t in scheduler.timesteps:
        latent_in = torch.cat([latents, latents], dim=0)
        latent_in = scheduler.scale_model_input(latent_in, t)
        noise_pred = unet(latent_in, t, encoder_hidden_states=encoder_hidden_states).sample
        noise_uncond, noise_cond = noise_pred.chunk(2, dim=0)
        noise_pred = noise_uncond + guidance * (noise_cond - noise_uncond)
        latents = scheduler.step(noise_pred, t, latents).prev_sample
    return latents


@torch.no_grad()
def _generate_vanilla(
    unet, scheduler, text_cond, text_uncond,
    *, steps, guidance, seed, device, dtype,
):
    """Stock SD v1.5 sampling: text-only conditioning, original attn procs."""
    scheduler.set_timesteps(steps, device=device)
    encoder_hidden_states = torch.cat([text_uncond, text_cond], dim=0)
    generator = torch.Generator(device=device).manual_seed(seed)
    latents = torch.randn((1, 4, 64, 64), generator=generator, device=device, dtype=dtype)
    latents = latents * scheduler.init_noise_sigma
    for t in scheduler.timesteps:
        latent_in = torch.cat([latents, latents], dim=0)
        latent_in = scheduler.scale_model_input(latent_in, t)
        noise_pred = unet(latent_in, t, encoder_hidden_states=encoder_hidden_states).sample
        noise_uncond, noise_cond = noise_pred.chunk(2, dim=0)
        noise_pred = noise_uncond + guidance * (noise_cond - noise_uncond)
        latents = scheduler.step(noise_pred, t, latents).prev_sample
    return latents


@torch.no_grad()
def decode(vae, latents):
    latents = latents / 0.18215
    image = vae.decode(latents).sample
    image = (image.float() / 2 + 0.5).clamp(0, 1)
    arr = (image[0].permute(1, 2, 0).cpu().numpy() * 255).round().astype("uint8")
    return Image.fromarray(arr)


def _label_image(img, title, caption):
    """Add a title strip above the image (60 px) and wrapped caption below (80 px)."""
    W, H = img.size
    strip_top = 60
    strip_bot = 80
    out = Image.new("RGB", (W, H + strip_top + strip_bot), (20, 20, 20))
    out.paste(img, (0, strip_top))
    draw = ImageDraw.Draw(out)
    try:
        font_title = ImageFont.truetype("DejaVuSans-Bold.ttf", 28)
        font_cap = ImageFont.truetype("DejaVuSans.ttf", 16)
    except OSError:
        font_title = ImageFont.load_default()
        font_cap = ImageFont.load_default()
    draw.text((16, 16), title, fill=(255, 255, 255), font=font_title)
    # Wrap caption naively
    max_chars = 60
    lines = [caption[i:i + max_chars] for i in range(0, len(caption), max_chars)][:3]
    for j, line in enumerate(lines):
        draw.text((16, H + strip_top + 8 + j * 22), line, fill=(200, 200, 200), font=font_cap)
    return out


def main():
    args = parse_args()
    device = torch.device(args.device)
    dtype = torch.float16
    out_dir = Path(args.out_dir)
    (out_dir / "individual").mkdir(parents=True, exist_ok=True)

    # Frozen SD v1.5 stack
    tokenizer = CLIPTokenizer.from_pretrained(args.base, subfolder="tokenizer")
    text_encoder = CLIPTextModel.from_pretrained(args.base, subfolder="text_encoder").to(device, dtype=dtype)
    vae = AutoencoderKL.from_pretrained(args.base, subfolder="vae").to(device, dtype=dtype)
    unet = UNet2DConditionModel.from_pretrained(args.base, subfolder="unet").to(device, dtype=dtype)
    scheduler = DDIMScheduler.from_pretrained(args.base, subfolder="scheduler")
    for m in (text_encoder, vae, unet):
        m.eval(); m.requires_grad_(False)

    # Snapshot the pristine attn processors BEFORE installing the adapter.
    # We swap these back in for the `vanilla` panel so the UNet runs as
    # stock SD v1.5 (no HDAttnProcessor touching cross-attn at all).
    vanilla_attn_procs = dict(unet.attn_processors)

    # Adapter
    num_tokens_per_prop = [args.num_queries] * len(PROPERTY_NAMES)
    resampler_bank = PropertyResamplerBank(
        property_names=PROPERTY_NAMES,
        dim=unet.config.cross_attention_dim,
        depth=args.resampler_depth,
        heads=args.resampler_heads,
        num_queries=args.num_queries,
        ff_mult=args.resampler_ff_mult,
    )
    adapter_modules = install_hd_adapter(
        unet, property_names=PROPERTY_NAMES,
        num_tokens_per_prop=num_tokens_per_prop,
        scale=args.scale, warm_start=False,
    )
    hd_attn_procs = dict(unet.attn_processors)
    adapter = HDIPAdapter(unet=unet, resampler_bank=resampler_bank, adapter_modules=adapter_modules)
    sd = torch.load(args.checkpoint, map_location="cpu")
    adapter.load_state_dict_for_save(sd, strict=True)
    adapter.to(device, dtype=dtype)
    adapter.eval()

    # One sample's features + caption
    shard = torch.load(args.shard, map_location="cpu", weights_only=False)
    key = shard.get("keys", [""] * (args.idx + 1))[args.idx]
    prop_feats_full = {
        p: shard[p][args.idx].unsqueeze(0).to(device, dtype=dtype) for p in PROPERTY_NAMES
    }
    caption = args.caption or f"key={key}"

    text_cond = _caption_cond(tokenizer, text_encoder, caption, device)
    text_uncond = _caption_uncond(tokenizer, text_encoder, device)

    # Render panels
    panels = []
    for variant in VARIANTS:
        if variant == "vanilla":
            # Stock SD v1.5: swap original attn processors, condition on text
            # only (no property tokens concatenated), restore HD procs after.
            unet.set_attn_processor(vanilla_attn_procs)
            latents = _generate_vanilla(
                unet, scheduler, text_cond, text_uncond,
                steps=args.steps, guidance=args.guidance, seed=args.seed,
                device=device, dtype=dtype,
            )
            unet.set_attn_processor(hd_attn_procs)
        else:
            if variant == "none":
                keep = []
            elif variant == "all":
                keep = PROPERTY_NAMES
            else:
                keep = [variant]
            pf = _mask_prop_feats(prop_feats_full, keep)
            latents = generate(
                adapter, unet, scheduler, tokenizer, text_encoder,
                pf, text_cond, text_uncond,
                steps=args.steps, guidance=args.guidance, seed=args.seed,
                device=device, dtype=dtype,
            )
        img = decode(vae, latents)
        img.save(out_dir / "individual" / f"{variant}.png")
        panels.append(_label_image(img, variant, caption))
        print(f"  panel '{variant}' done", flush=True)

    # Stitch: horizontal strip
    W, H = panels[0].size
    strip = Image.new("RGB", (W * len(panels), H), (20, 20, 20))
    for i, p in enumerate(panels):
        strip.paste(p, (i * W, 0))
    grid_path = out_dir / "grid.png"
    strip.save(grid_path)
    print(f"-> wrote {grid_path}", flush=True)

    if args.symlink:
        link = Path(args.symlink)
        link.parent.mkdir(parents=True, exist_ok=True)
        if link.is_symlink() or link.exists():
            link.unlink()
        os.symlink(grid_path, link)
        print(f"-> updated symlink {link} -> {grid_path}", flush=True)


if __name__ == "__main__":
    main()
