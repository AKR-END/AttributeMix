"""
Per-anchor 7-panel grid (vanilla / none / shape / color / texture / scene / all)
against a fixed val anchor JSON, for any model variant.

Same yaml drives architecture: training/configs/<variant>.yaml carries the
model.type + token settings. Pass --checkpoint to load weights, --valset to
pick anchors, --out_dir for output PNGs.

Usage:
    python evaluation/eval.py \
        --config training/configs/ip_plus.yaml \
        --checkpoint /ssd_scratch/eshaansharma/checkpoints/v3_ip_plus/checkpoint-2500/adapter.pt \
        --valset /ssd_scratch/eshaansharma/valset/valset.json \
        --out_dir /ssd_scratch/eshaansharma/eval_v3_ip_plus/checkpoint-2500 \
        --symlink /ssd_scratch/eshaansharma/eval_v3_ip_plus/latest
"""

import argparse
import json
import os
import sys
from pathlib import Path

import torch
import yaml
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from diffusers import AutoencoderKL, DDIMScheduler, UNet2DConditionModel
from transformers import CLIPTextModel, CLIPTokenizer

from training.models import build_model


PROPERTY_NAMES = ["shape", "color", "texture", "scene"]
VARIANTS = ["vanilla", "none"] + PROPERTY_NAMES + ["all"]


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True,
                   help="yaml that built the checkpoint (model + data settings)")
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--valset", required=True)
    p.add_argument("--out_dir", required=True)
    p.add_argument("--symlink", default=None)
    p.add_argument("--steps", type=int, default=30)
    p.add_argument("--guidance", type=float, default=7.5)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="cuda")
    p.add_argument("--max_per_type", type=int, default=None,
                   help="If set, keep only first N anchors of each type")
    return p.parse_args()


# ---------------------------------------------------------------------------
# Slicing utility — keep prop_feats consistent with what the model trained on
# ---------------------------------------------------------------------------


def _slice_for_model(t: torch.Tensor, use_cls: bool, use_patches: bool) -> torch.Tensor:
    """t: (T, D). T==256 (legacy) or 257 (CLS+patches)."""
    if t.shape[0] == 256:
        return t
    if use_cls and use_patches: return t
    if use_cls: return t[0:1]
    return t[1:]


def _make_drop_mask(property_names, keep, B, device):
    """drop_mask[p] is True for props NOT in `keep` — mirrors training.
    Applied at encoder output, so dropped properties contribute literally
    zero to cross-attn (equivalent to scale=0 at that adapter)."""
    return {
        p: torch.tensor([p not in keep] * B, dtype=torch.bool, device=device)
        for p in property_names
    }


# ---------------------------------------------------------------------------
# Generation (same routines as before; just inlined here)
# ---------------------------------------------------------------------------


@torch.no_grad()
def _text_embed(tokenizer, text_encoder, captions, device):
    tok = tokenizer(captions, padding="max_length", truncation=True,
                    max_length=tokenizer.model_max_length,
                    return_tensors="pt").to(device)
    return text_encoder(tok.input_ids, attention_mask=tok.attention_mask)[0]


@torch.no_grad()
def _generate_with_adapter(adapter, unet, scheduler, prop_feats, text_cond,
                           text_uncond, *, steps, guidance, seed, device, dtype,
                           drop_mask=None):
    scheduler.set_timesteps(steps, device=device)
    prop_tokens_cond = adapter.encode_prop(prop_feats, drop_mask=drop_mask)
    prop_tokens_uncond = torch.zeros_like(prop_tokens_cond)
    cond = torch.cat([text_cond, prop_tokens_cond], dim=1)
    uncond = torch.cat([text_uncond, prop_tokens_uncond], dim=1)
    encoder_hidden_states = torch.cat([uncond, cond], dim=0)
    gen = torch.Generator(device=device).manual_seed(seed)
    latents = torch.randn((1, 4, 64, 64), generator=gen, device=device, dtype=dtype)
    latents = latents * scheduler.init_noise_sigma
    for t in scheduler.timesteps:
        latent_in = scheduler.scale_model_input(torch.cat([latents, latents], dim=0), t)
        nu, nc = unet(latent_in, t, encoder_hidden_states=encoder_hidden_states).sample.chunk(2, dim=0)
        noise_pred = nu + guidance * (nc - nu)
        latents = scheduler.step(noise_pred, t, latents).prev_sample
    return latents


@torch.no_grad()
def _generate_vanilla(unet, scheduler, text_cond, text_uncond, *,
                      steps, guidance, seed, device, dtype):
    scheduler.set_timesteps(steps, device=device)
    encoder_hidden_states = torch.cat([text_uncond, text_cond], dim=0)
    gen = torch.Generator(device=device).manual_seed(seed)
    latents = torch.randn((1, 4, 64, 64), generator=gen, device=device, dtype=dtype)
    latents = latents * scheduler.init_noise_sigma
    for t in scheduler.timesteps:
        latent_in = scheduler.scale_model_input(torch.cat([latents, latents], dim=0), t)
        nu, nc = unet(latent_in, t, encoder_hidden_states=encoder_hidden_states).sample.chunk(2, dim=0)
        noise_pred = nu + guidance * (nc - nu)
        latents = scheduler.step(noise_pred, t, latents).prev_sample
    return latents


@torch.no_grad()
def _decode(vae, latents):
    latents = latents / 0.18215
    img = vae.decode(latents).sample
    img = (img.float() / 2 + 0.5).clamp(0, 1)
    arr = (img[0].permute(1, 2, 0).cpu().numpy() * 255).round().astype("uint8")
    return Image.fromarray(arr)


def _label_image(img, title, caption):
    W, H = img.size
    out = Image.new("RGB", (W, H + 60 + 80), (20, 20, 20))
    out.paste(img, (0, 60))
    draw = ImageDraw.Draw(out)
    try:
        ft = ImageFont.truetype("DejaVuSans-Bold.ttf", 28)
        fc = ImageFont.truetype("DejaVuSans.ttf", 16)
    except OSError:
        ft = fc = ImageFont.load_default()
    draw.text((16, 16), title, fill=(255, 255, 255), font=ft)
    lines = [caption[i:i + 60] for i in range(0, len(caption), 60)][:3]
    for j, line in enumerate(lines):
        draw.text((16, H + 60 + 8 + j * 22), line, fill=(200, 200, 200), font=fc)
    return out


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


@torch.no_grad()
def main():
    args = parse_args()
    cfg = yaml.safe_load(open(args.config))
    device = torch.device(args.device)
    dtype = torch.float16
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    valset = json.loads(Path(args.valset).read_text())
    anchors = valset["anchors"]
    if args.max_per_type:
        seen = {}
        kept = []
        for a in anchors:
            seen[a["type"]] = seen.get(a["type"], 0) + 1
            if seen[a["type"]] <= args.max_per_type:
                kept.append(a)
        anchors = kept
    print(f"Loaded {len(anchors)} anchors from {args.valset}", flush=True)

    base = cfg["pretrained"]["base_model"]
    tokenizer = CLIPTokenizer.from_pretrained(base, subfolder="tokenizer")
    text_encoder = CLIPTextModel.from_pretrained(base, subfolder="text_encoder").to(device, dtype=dtype)
    vae = AutoencoderKL.from_pretrained(base, subfolder="vae").to(device, dtype=dtype)
    unet = UNet2DConditionModel.from_pretrained(base, subfolder="unet").to(device, dtype=dtype)
    scheduler = DDIMScheduler.from_pretrained(base, subfolder="scheduler")
    for m in (text_encoder, vae, unet):
        m.eval(); m.requires_grad_(False)

    vanilla_attn_procs = dict(unet.attn_processors)

    # Build adapter via the same factory training used. Override warm_start
    # to False so we don't waste compute warming weights we're about to load.
    cfg_eval = {**cfg}
    cfg_eval["model"] = {**cfg["model"], "warm_start": False}
    adapter, num_tokens_per_prop = build_model(unet, cfg_eval)
    hd_attn_procs = dict(unet.attn_processors)

    sd = torch.load(args.checkpoint, map_location="cpu")
    adapter.load_state_dict_for_save(sd, strict=True)
    adapter.to(device, dtype=dtype); adapter.eval()
    print(f"model.type={cfg['model']['type']} num_tokens_per_prop={num_tokens_per_prop}", flush=True)

    use_cls = cfg["data"].get("use_class_token", True)
    use_patches = cfg["data"].get("use_patch_tokens", True)

    shard_cache: dict = {}
    def _load_shard(path):
        if path not in shard_cache:
            shard_cache[path] = torch.load(path, map_location="cpu", weights_only=False)
        return shard_cache[path]

    index_rows = []
    for ai, anchor in enumerate(anchors):
        print(f"\n[{ai+1}/{len(anchors)}] {anchor['id']} ({anchor['type']})  "
              f"key={anchor['key']}  cap={anchor['caption'][:60]!r}", flush=True)

        shard = _load_shard(anchor["shard"])
        idx = anchor["idx"]
        prop_feats_full = {
            p: _slice_for_model(shard[p][idx], use_cls, use_patches)
                .unsqueeze(0).to(device, dtype=dtype)
            for p in PROPERTY_NAMES
        }
        caption = anchor["caption"]
        text_cond = _text_embed(tokenizer, text_encoder, [caption], device)
        text_uncond = _text_embed(tokenizer, text_encoder, [""], device)

        panels = []
        for v in VARIANTS:
            if v == "vanilla":
                unet.set_attn_processor(dict(vanilla_attn_procs))
                latents = _generate_vanilla(
                    unet, scheduler, text_cond, text_uncond,
                    steps=args.steps, guidance=args.guidance, seed=args.seed,
                    device=device, dtype=dtype,
                )
                unet.set_attn_processor(dict(hd_attn_procs))
            else:
                keep = (PROPERTY_NAMES if v == "all"
                        else [] if v == "none" else [v])
                drop_mask = _make_drop_mask(PROPERTY_NAMES, keep, B=1, device=device)
                latents = _generate_with_adapter(
                    adapter, unet, scheduler, prop_feats_full, text_cond, text_uncond,
                    steps=args.steps, guidance=args.guidance, seed=args.seed,
                    device=device, dtype=dtype, drop_mask=drop_mask,
                )
            img = _decode(vae, latents)
            panels.append((v, img))
            if v == "all":
                index_rows.append((anchor, img))

        labelled = [_label_image(img, f"{anchor['id']}/{vname}", caption)
                    for vname, img in panels]
        W, H = labelled[0].size
        strip = Image.new("RGB", (W * len(labelled), H), (20, 20, 20))
        for i, p in enumerate(labelled):
            strip.paste(p, (i * W, 0))
        grid_path = out_dir / f"{anchor['id']}.png"
        strip.save(grid_path)
        print(f"  -> {grid_path}", flush=True)

    if index_rows:
        items = [_label_image(img, a["id"], f"[{a['type']}] {a['caption']}")
                 for a, img in index_rows]
        W, H = items[0].size
        col = Image.new("RGB", (W, H * len(items)), (20, 20, 20))
        for i, p in enumerate(items):
            col.paste(p, (0, i * H))
        col.save(out_dir / "index.png")
        print(f"\n-> wrote index {out_dir/'index.png'}", flush=True)

    if args.symlink:
        link = Path(args.symlink)
        link.parent.mkdir(parents=True, exist_ok=True)
        if link.is_symlink() or link.exists():
            link.unlink()
        os.symlink(out_dir, link)
        print(f"-> symlink {link} -> {out_dir}", flush=True)


if __name__ == "__main__":
    main()
