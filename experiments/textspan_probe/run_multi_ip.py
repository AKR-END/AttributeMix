"""TextSpan x multi-IP-Adapter probe.

Variant of run.py that loads THREE pretrained IP-Adapter instances side
by side — one per property (shape, color, lighting). Each instance gets
its own per-property CLIP embed (via the paper-faithful TextSpan
projection from feature_extract/textspan.py); the SD UNet's cross-attn
sums their contributions, so the property streams compose additively
instead of being mutually exclusive across columns.

Per row we generate:
    conditioning | text only | full CLIP | shape | color | lighting | mixed

The single-property columns turn on exactly one IP at args.ip_scale
(others scale=0); the mixed column turns on all three at args.mix_scale
each. This isolates the question: does additive composition over IP
streams transfer multiple decomposed properties to the same image?

Diffusers supports this natively: passing weight_name as a list to
pipe.load_ip_adapter creates N independent ImageProjection layers and
N sets of (to_k_ip, to_v_ip) per cross-attn, mixed via per-IP scales.
The MultiIPAdapterImageProjection module then expects
ip_adapter_image_embeds to be a list of N 3-D tensors.

No fine-tuning. Pure inference probe.
"""
import argparse
import os
import sys
from pathlib import Path
from typing import Dict, List

# Default to the existing scratch cache.
os.environ.setdefault("HF_HOME", "/ssd_scratch/eshaansharma/cache/hf")
os.environ.setdefault("HF_HUB_CACHE", "/ssd_scratch/eshaansharma/cache/hf/hub")

import torch
from PIL import Image, ImageDraw, ImageFont

from diffusers import StableDiffusionPipeline, DDIMScheduler

sys.path.insert(0, str(Path(__file__).parent))
from prs import PRSDecomposer
from probes import PROPERTY_PROBES, PROMPTS

# Reuse the heavy lifting from run.py: model loaders, CLIP/text encoder
# loading, the paper-faithful projection, fit JSON parser, grid + label
# helpers.
from run import (
    CLIP_VITH_REPO, IP_ADAPTER_REPO, IP_ADAPTER_SUBFOLDER,
    IP_ADAPTER_WEIGHT, SD15_REPO,
    load_clip_vit_h, load_textspan_fit, encode_text_bank,
    project_property_embed,
    _label, _slugify, build_grid,
)


# -----------------------------------------------------------------------------
# Multi-IP pipeline + generation
# -----------------------------------------------------------------------------

def load_pipeline_multi(image_encoder, n_ip: int, device, dtype) -> StableDiffusionPipeline:
    """SD 1.5 + N copies of vanilla IP-Adapter loaded side by side. Each
    copy has its own ImageProjection layer and its own per-cross-attn
    (to_k_ip, to_v_ip). Per-IP scales are settable independently."""
    pipe = StableDiffusionPipeline.from_pretrained(
        SD15_REPO,
        torch_dtype=dtype,
        safety_checker=None,
        requires_safety_checker=False,
    )
    pipe.scheduler = DDIMScheduler.from_config(pipe.scheduler.config)
    pipe = pipe.to(device)

    # weight_name as a list -> N IP-Adapter instances. subfolder broadcasts.
    pipe.load_ip_adapter(
        IP_ADAPTER_REPO,
        subfolder=IP_ADAPTER_SUBFOLDER,
        weight_name=[IP_ADAPTER_WEIGHT] * n_ip,
        image_encoder_folder=None,
    )
    pipe.set_ip_adapter_scale([0.0] * n_ip)

    pipe.register_modules(image_encoder=image_encoder)
    return pipe


def make_multi_embeds(
    embeds_per_ip: List[torch.Tensor],          # length N, each (1, D)
    device: torch.device,
    dtype: torch.dtype,
) -> List[torch.Tensor]:
    """Pack a per-IP embed list into the format
    pipeline.prepare_ip_adapter_image_embeds expects when given directly:
    a list of N 3-D tensors of shape (2=neg+pos, num_images=1, D)."""
    out = []
    for e in embeds_per_ip:
        pos = e.to(device=device, dtype=dtype).view(1, 1, -1)
        neg = torch.zeros_like(pos)
        out.append(torch.cat([neg, pos], dim=0))
    return out


def generate_multi(
    pipe: StableDiffusionPipeline,
    prompt: str,
    embeds_per_ip: List[torch.Tensor],
    scales: List[float],
    seed: int,
    steps: int,
    guidance: float,
    dtype: torch.dtype,
) -> Image.Image:
    """Generate one image with the multi-IP pipeline. embeds_per_ip and
    scales must have the same length (one entry per loaded IP)."""
    assert len(embeds_per_ip) == len(scales), \
        f"embeds {len(embeds_per_ip)} vs scales {len(scales)}"
    pipe.set_ip_adapter_scale(list(scales))
    g = torch.Generator(device=pipe.device).manual_seed(seed)
    ip_embeds = make_multi_embeds(embeds_per_ip, pipe.device, dtype)
    out = pipe(
        prompt=prompt,
        negative_prompt="lowres, blurry, distorted",
        ip_adapter_image_embeds=ip_embeds,
        num_inference_steps=steps,
        guidance_scale=guidance,
        generator=g,
        height=512,
        width=512,
    )
    return out.images[0]


# -----------------------------------------------------------------------------
# Main
# -----------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="data")
    ap.add_argument("--images_dir", default=None,
                    help="Override the conditioning image directory.")
    ap.add_argument("--output_dir", default="experiments/textspan_probe/out_multi_ip")
    ap.add_argument("--textspan_fit", required=True,
                    help="Path to a paper-faithful TextSpan fit JSON. "
                         "Required: this script does not implement the "
                         "cosine fallback (needs the basis triples for "
                         "projection).")
    ap.add_argument("--cap_per_property", type=int, default=8,
                    help="Cap each property's bucket to top-K heads by "
                         "variance_explained.")
    ap.add_argument("--steps", type=int, default=30)
    ap.add_argument("--guidance", type=float, default=7.5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--ip_scale", type=float, default=0.7,
                    help="Scale for single-property columns and the full-"
                         "CLIP column (the active IP at this scale, others 0).")
    ap.add_argument("--mix_scale", type=float, default=None,
                    help="Per-IP scale in the mixed column. Defaults to "
                         "args.ip_scale (each IP at the same magnitude as "
                         "its single-property column; total cross-attn IP "
                         "contribution is ~3x). Lower it (e.g. ip_scale/3) "
                         "to keep total magnitude comparable to a single IP.")
    ap.add_argument("--norm_match", action=argparse.BooleanOptionalAction, default=True,
                    help="Rescale property embedding norm to match full CLIP embed.")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.float16 if device.type == "cuda" else torch.float32
    mix_scale = args.mix_scale if args.mix_scale is not None else args.ip_scale

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    images_dir = Path(args.images_dir) if args.images_dir else Path(args.data_dir) / "images"
    image_paths = sorted(images_dir.glob("*.png"))
    if not image_paths:
        raise SystemExit(f"No PNG images in {images_dir}")

    # Property order is the order of IP-Adapter instances; each property is
    # bound to one IP. Must match the keys in the TextSpan fit.
    properties = list(PROPERTY_PROBES.keys())  # [shape, color, lighting]
    n_ip = len(properties)
    prop_to_ip = {p: i for i, p in enumerate(properties)}

    # ------------------------------------------------------------------
    # Models
    # ------------------------------------------------------------------
    print("[1/5] Loading OpenCLIP ViT-H/14 (vision + text)...")
    image_encoder, text_encoder, tokenizer, image_processor = load_clip_vit_h(device, dtype)

    print(f"[2/5] Loading TextSpan fit: {args.textspan_fit}")
    fit_buckets, fit_property_basis, fit_text_bank = load_textspan_fit(
        args.textspan_fit, properties, cap_per_property=args.cap_per_property
    )
    for p in properties:
        n_basis = len(fit_property_basis[p])
        print(f"  {p:8s} -> IP[{prop_to_ip[p]}], "
              f"{len(fit_buckets[p]):3d} heads, {n_basis:4d} basis triples: {fit_buckets[p]}")
    print(f"[2b/5] Re-encoding text bank ({len(fit_text_bank)} prompts)...")
    fit_text_embeddings = encode_text_bank(
        fit_text_bank, text_encoder, tokenizer, device, dtype
    )
    del text_encoder
    if device.type == "cuda":
        torch.cuda.empty_cache()

    print(f"[3/5] Loading SD 1.5 + {n_ip} IP-Adapter instances...")
    pipe = load_pipeline_multi(image_encoder, n_ip, device, dtype)
    decomp = PRSDecomposer(image_encoder)
    print(f"  scales (singles): {args.ip_scale} on the active IP")
    print(f"  scales (mixed):   {mix_scale} on each of the {n_ip} IPs (total ~{n_ip * mix_scale:.2f})")

    # ------------------------------------------------------------------
    # Per-image: decompose + project to per-property embeds (constant
    # across prompts for a given conditioning image).
    # ------------------------------------------------------------------
    per_image: Dict[str, dict] = {}
    head_log = []
    for img_path in image_paths:
        name = img_path.stem
        print(f"[4a] {name}: decomposing + projecting...")
        pil = Image.open(img_path).convert("RGB")
        pixel_values = image_processor(images=pil, return_tensors="pt").pixel_values
        pixel_values = pixel_values.to(device=device, dtype=dtype)
        contribs, full_embed = decomp(pixel_values)            # (L, H, 1, D), (1, D)

        prop_embeds = project_property_embed(
            contribs, fit_property_basis, fit_text_embeddings,
            full_embed, norm_match=args.norm_match,
        )

        per_image[name] = dict(
            pil=pil, full_embed=full_embed, prop_embeds=prop_embeds,
        )
        for p in properties:
            head_log.append((name, p, fit_buckets[p]))

    # ------------------------------------------------------------------
    # Per-prompt: generate columns for each conditioning image.
    # Columns: cond | text only | full | shape | color | lighting | mixed
    # ------------------------------------------------------------------
    col_titles = ["conditioning", "text only", "full CLIP"] + properties + ["mixed S+C+L"]

    for prompt in PROMPTS:
        slug = _slugify(prompt)
        prompt_dir = out_dir / "by_prompt" / slug
        prompt_dir.mkdir(parents=True, exist_ok=True)
        print(f"[4b] generating panel for prompt: {prompt!r}")

        rows = []
        row_titles = []
        for name, bag in per_image.items():
            pil = bag["pil"]
            full_embed = bag["full_embed"]
            prop_embeds = bag["prop_embeds"]
            zero = torch.zeros_like(full_embed)

            # text only: all IPs at scale=0
            embeds_zero = [zero for _ in range(n_ip)]
            scales_off = [0.0] * n_ip
            gen_text_only = generate_multi(
                pipe, prompt, embeds_zero, scales_off,
                args.seed, args.steps, args.guidance, dtype,
            )

            # full CLIP: feed full_embed to IP[0] at args.ip_scale, others 0
            embeds_full = [full_embed] + [zero] * (n_ip - 1)
            scales_full = [args.ip_scale] + [0.0] * (n_ip - 1)
            gen_full = generate_multi(
                pipe, prompt, embeds_full, scales_full,
                args.seed, args.steps, args.guidance, dtype,
            )

            # single property columns: only that IP active with its embed
            single_imgs: Dict[str, Image.Image] = {}
            for p in properties:
                ip_idx = prop_to_ip[p]
                embeds_p = [zero] * n_ip
                embeds_p[ip_idx] = prop_embeds[p]
                scales_p = [0.0] * n_ip
                scales_p[ip_idx] = args.ip_scale
                single_imgs[p] = generate_multi(
                    pipe, prompt, embeds_p, scales_p,
                    args.seed, args.steps, args.guidance, dtype,
                )

            # mixed: all IPs active with their respective property embeds
            embeds_mixed = [prop_embeds[p] for p in properties]
            scales_mixed = [mix_scale] * n_ip
            gen_mixed = generate_multi(
                pipe, prompt, embeds_mixed, scales_mixed,
                args.seed, args.steps, args.guidance, dtype,
            )

            row = [pil, gen_text_only, gen_full] + [single_imgs[p] for p in properties] + [gen_mixed]
            row[0] = _label(row[0], "cond")
            row[1] = _label(row[1], "text only")
            row[2] = _label(row[2], "full")
            for i, p in enumerate(properties):
                row[3 + i] = _label(row[3 + i], p)
            row[-1] = _label(row[-1], "mixed")
            rows.append(row)
            row_titles.append(name)

            # Per-row strip with prompt header:
            strip_w = sum(im.width for im in row)
            strip_body_h = max(im.height for im in row)
            header_h = 32
            strip = Image.new("RGB", (strip_w, strip_body_h + header_h), (30, 30, 30))
            sd = ImageDraw.Draw(strip)
            try:
                sf = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 18)
            except Exception:
                sf = ImageFont.load_default()
            sd.text((8, 6), f"prompt: {prompt}  |  ip_scale={args.ip_scale}  mix_scale={mix_scale}",
                    fill=(255, 255, 255), font=sf)
            x = 0
            for im in row:
                strip.paste(im, (x, header_h))
                x += im.width
            strip.save(prompt_dir / f"{name}_strip.png")

        grid = build_grid(rows, col_titles, row_titles, prompt=prompt)
        grid.save(prompt_dir / "grid.png")

    # Head-bucket log shared across prompts.
    log_path = out_dir / "selected_heads.txt"
    with open(log_path, "w") as f:
        f.write(f"K={n_ip} ip_scale={args.ip_scale} mix_scale={mix_scale} "
                f"cap_per_property={args.cap_per_property}\n\n")
        for name, prop, heads in head_log:
            f.write(f"{name:20s} {prop:8s} {heads}\n")

    print(f"Saved {len(PROMPTS)} per-prompt panels under: {out_dir / 'by_prompt'}")
    print(f"Saved head log: {log_path}")


if __name__ == "__main__":
    main()
