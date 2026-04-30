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
import io
import os
import sys
import tarfile
import urllib.request
from pathlib import Path

import torch
import yaml
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from diffusers import AutoencoderKL, DDIMScheduler, UNet2DConditionModel
from transformers import CLIPTextModel, CLIPTokenizer

from training.models import build_model


PROPERTY_NAMES = ["shape", "color", "texture", "scene"]
# vanilla  — UNet with original attn processors (no adapter at all)
# none     — trained adapter; every head scale=0 (true vanilla-equivalent)
# all_0    — trained adapter; full scales, but all property feats zeroed
#            (probes the residual prior: resampler ghost tokens at scale=1)
# <prop>   — trained adapter; only that property's head active (others scale=0)
# all      — trained adapter; every property active
VARIANTS = ["vanilla", "none", "all_0"] + PROPERTY_NAMES + ["all"]


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", type=str, required=True)
    p.add_argument("--config", type=str, required=True,
                   help="Path to the training yaml the checkpoint was trained "
                        "with (e.g. training/configs/paper_baseline.yaml). "
                        "Selects the model variant + encoder shape.")
    p.add_argument("--shard", type=str, required=True)
    p.add_argument("--idx", type=int, default=0)
    p.add_argument("--caption", type=str, default="")
    p.add_argument("--out_dir", type=str, required=True)
    p.add_argument("--symlink", type=str, default=None,
                   help="symlink updated to point at the grid PNG of this run")
    p.add_argument("--base", type=str, default=None,
                   help="Override pretrained.base_model from the yaml.")
    p.add_argument("--scale", type=float, default=None,
                   help="Override model.scale from the yaml at eval time.")
    p.add_argument("--steps", type=int, default=30)
    p.add_argument("--guidance", type=float, default=7.5)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--data_dir", type=str, default="/ssd_scratch/akr/data/laion-aesthetics",
                   help="Directory of LAION tar shards; used to fetch the source image for the 'cond' panel.")
    p.add_argument("--source_image", type=str, default=None,
                   help="Optional explicit path to the conditioning image. Overrides tar lookup.")
    return p.parse_args()


def load_eval_cfg(args):
    """Load the training yaml and apply CLI overrides relevant to eval.

    `warm_start` is forced off — the checkpoint will overwrite to_k_ip /
    to_v_ip anyway, and copying UNet weights into them first wastes a
    full UNet pass before we throw the result away.
    """
    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    if args.base is not None:
        cfg["pretrained"]["base_model"] = args.base
    if args.scale is not None:
        cfg["model"]["scale"] = float(args.scale)
    cfg["model"]["warm_start"] = False
    return cfg


def build_adapter(unet, cfg, checkpoint_path, device, dtype):
    """Build the HDIPAdapter for `cfg`'s variant and load `checkpoint_path`.

    Returns (adapter, hd_attn_procs) where `hd_attn_procs` is a snapshot
    of the UNet's attn_processors *after* HDAttnProcessor install — used
    by the eval loop to restore HD processors after rendering the
    `vanilla` panel (which temporarily swaps in the pristine procs).
    """
    adapter, _ = build_model(unet, cfg)
    hd_attn_procs = dict(unet.attn_processors)
    sd = torch.load(checkpoint_path, map_location="cpu")
    adapter.load_state_dict_for_save(sd, strict=True)
    adapter.to(device, dtype=dtype)
    adapter.eval()
    return adapter, hd_attn_procs


_PARQUET_KEY_URL_CACHE: dict = {}


def _key_to_url_from_parquet(parquet_path, key):
    """Cached lookup of `key → url` from a per-shard parquet file."""
    parquet_path = str(parquet_path)
    if parquet_path not in _PARQUET_KEY_URL_CACHE:
        try:
            import pyarrow.parquet as pq
            t = pq.read_table(parquet_path, columns=["key", "url"])
            _PARQUET_KEY_URL_CACHE[parquet_path] = dict(
                zip(t.column("key").to_pylist(), t.column("url").to_pylist())
            )
        except Exception as e:
            print(f"  [source] failed to read parquet {parquet_path}: {e}", flush=True)
            _PARQUET_KEY_URL_CACHE[parquet_path] = {}
    return _PARQUET_KEY_URL_CACHE[parquet_path].get(key)


def _fetch_image_from_url(url, timeout=10):
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=timeout) as r:
            data = r.read()
        return Image.open(io.BytesIO(data)).convert("RGB")
    except Exception as e:
        print(f"  [source] URL fetch failed ({url[:80]}): {e}", flush=True)
        return None


def fetch_image_from_tar(shard_basename, key, data_dir):
    """Fetch image `key` from the tar that holds it.

    img2dataset numbers keys globally as ``f"{tar_num:05d}{within:04d}"``,
    so ``int(key) // 10000`` gives the LAION tar number — *not* the
    feature-shard ordinal. We open ``<data_dir>/<tar_num>.tar`` and
    extract ``<key>.jpg`` (falling back to jpeg/png/webp). If the tar
    is missing or the key isn't in it, falls back to looking up the
    URL in the sibling ``<tar_num>.parquet`` and downloading directly.
    Returns a PIL.Image or None if every path fails.

    `shard_basename` is kept for logging context only.
    """
    try:
        shard_num = f"{int(key) // 10000:05d}"
    except (TypeError, ValueError):
        print(f"  [source] non-numeric key {key!r}", flush=True)
        return None
    tar_path = Path(data_dir) / f"{shard_num}.tar"
    if tar_path.exists():
        try:
            with tarfile.open(tar_path, "r") as tf:
                for ext in ("jpg", "jpeg", "png", "webp"):
                    name = f"{key}.{ext}"
                    try:
                        f = tf.extractfile(name)
                    except KeyError:
                        f = None
                    if f is not None:
                        return Image.open(io.BytesIO(f.read())).convert("RGB")
        except Exception as e:
            print(f"  [source] error reading {tar_path}: {e}", flush=True)
        print(f"  [source] key {key} not in {tar_path}; trying URL fallback", flush=True)

    parquet_path = Path(data_dir) / f"{shard_num}.parquet"
    if not parquet_path.exists():
        print(f"  [source] no tar and no parquet for shard {shard_num}", flush=True)
        return None
    url = _key_to_url_from_parquet(parquet_path, key)
    if not url:
        print(f"  [source] key {key} has no URL in {parquet_path}", flush=True)
        return None
    return _fetch_image_from_url(url)


def _load_source_image(args, key):
    """Fetch the conditioning image for `key` from a tar shard or explicit path.

    Returns a PIL.Image or None if not found.
    """
    if args.source_image:
        try:
            return Image.open(args.source_image).convert("RGB")
        except Exception as e:
            print(f"  [source] failed to open {args.source_image}: {e}", flush=True)
            return None
    return fetch_image_from_tar(args.shard, key, args.data_dir)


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
def set_hd_scale(unet, scale):
    """Set the per-property IP scale on every HD attn processor in the UNet.

    `scale` can be a float (applied uniformly across every property) or a
    dict mapping property name -> scale (per-property override). Passing
    0.0 for a property disables that head's K/V contribution entirely.
    """
    for proc in unet.attn_processors.values():
        if hasattr(proc, "set_scale"):
            if isinstance(scale, dict):
                proc.set_scale(scale)
            else:
                proc.set_scale(float(scale))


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
    cfg = load_eval_cfg(args)
    base = cfg["pretrained"]["base_model"]
    eval_scale = float(cfg["model"].get("scale", 1.0))
    device = torch.device(args.device)
    dtype = torch.float16
    out_dir = Path(args.out_dir)
    (out_dir / "individual").mkdir(parents=True, exist_ok=True)

    # Frozen SD v1.5 stack
    tokenizer = CLIPTokenizer.from_pretrained(base, subfolder="tokenizer")
    text_encoder = CLIPTextModel.from_pretrained(base, subfolder="text_encoder").to(device, dtype=dtype)
    vae = AutoencoderKL.from_pretrained(base, subfolder="vae").to(device, dtype=dtype)
    unet = UNet2DConditionModel.from_pretrained(base, subfolder="unet").to(device, dtype=dtype)
    scheduler = DDIMScheduler.from_pretrained(base, subfolder="scheduler")
    for m in (text_encoder, vae, unet):
        m.eval(); m.requires_grad_(False)

    # Snapshot the pristine attn processors BEFORE installing the adapter.
    # We swap these back in for the `vanilla` panel so the UNet runs as
    # stock SD v1.5 (no HDAttnProcessor touching cross-attn at all).
    vanilla_attn_procs = dict(unet.attn_processors)

    adapter, hd_attn_procs = build_adapter(unet, cfg, args.checkpoint, device, dtype)

    # One sample's features + caption
    shard = torch.load(args.shard, map_location="cpu", weights_only=False)
    key = shard.get("keys", [""] * (args.idx + 1))[args.idx]
    prop_feats_full = {
        p: shard[p][args.idx].unsqueeze(0).to(device, dtype=dtype) for p in PROPERTY_NAMES
    }
    caption = args.caption or f"key={key}"

    text_cond = _caption_cond(tokenizer, text_encoder, caption, device)
    text_uncond = _caption_uncond(tokenizer, text_encoder, device)
    # Free GPU memory: text encoder is one-shot; VAE only needed for decode.
    text_encoder.to("cpu")
    vae.to("cpu")
    torch.cuda.empty_cache()

    # Render panels — start with the conditioning source image (if available)
    panels = []
    src_img = _load_source_image(args, key)
    if src_img is not None:
        src_resized = src_img.resize((512, 512), Image.LANCZOS)
        src_resized.save(out_dir / "individual" / "cond.png")
        panels.append(_label_image(src_resized, f"cond ({key})", caption))
        print(f"  panel 'cond' done", flush=True)
    else:
        print(f"  panel 'cond' skipped (no source image found)", flush=True)

    for variant in VARIANTS:
        if variant == "vanilla":
            # Stock SD v1.5: swap original attn processors, condition on text
            # only (no property tokens concatenated), restore HD procs after.
            # diffusers' set_attn_processor mutates the dict it's given, so
            # always pass a fresh copy.
            unet.set_attn_processor(dict(vanilla_attn_procs))
            latents = _generate_vanilla(
                unet, scheduler, text_cond, text_uncond,
                steps=args.steps, guidance=args.guidance, seed=args.seed,
                device=device, dtype=dtype,
            )
            unet.set_attn_processor(dict(hd_attn_procs))
        else:
            if variant == "none":
                keep = []
            elif variant == "all":
                keep = PROPERTY_NAMES
            elif variant == "all_0":
                # Zero feats fed to every head, but every head at full scale
                # — surfaces the residual prior the resampler bank emits on
                # zero input.
                keep = []
            else:
                keep = [variant]
            if variant == "all_0":
                pf = _mask_prop_feats(prop_feats_full, [])
                scale_map = {p: eval_scale for p in PROPERTY_NAMES}
            else:
                pf = _mask_prop_feats(prop_feats_full, keep)
                # Drive disentanglement directly via per-head scales: only
                # the kept properties contribute to cross-attn; the rest
                # get scale 0 so their resampler ghost tokens are nulled.
                scale_map = {
                    p: eval_scale if p in keep else 0.0 for p in PROPERTY_NAMES
                }
            set_hd_scale(unet, scale_map)
            latents = generate(
                adapter, unet, scheduler, tokenizer, text_encoder,
                pf, text_cond, text_uncond,
                steps=args.steps, guidance=args.guidance, seed=args.seed,
                device=device, dtype=dtype,
            )
            set_hd_scale(unet, eval_scale)
        # VAE shuttled to GPU only during decode to save memory on small GPUs.
        vae.to(device)
        img = decode(vae, latents)
        vae.to("cpu")
        img.save(out_dir / "individual" / f"{variant}.png")
        panels.append(_label_image(img, variant, caption))
        del latents
        torch.cuda.empty_cache()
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
