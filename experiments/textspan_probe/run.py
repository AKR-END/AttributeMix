"""TextSpan x IP-Adapter probe — no fine-tuning.

For each conditioning image in data/images/:
  1. Run OpenCLIP ViT-H-14 with attention hooks → per-(layer, head) contribution
     to the post-projection 1024-dim joint embedding.
  2. Score each head against per-property text directions (color / texture /
     shape / scene), pick top-K heads per property.
  3. Sum each property's heads → norm-matched 1024-dim "property embedding".
  4. Pass through vanilla IP-Adapter (`ip-adapter_sd15.bin`, ImageProjModel)
     and SD 1.5; generate a sample.
  5. Lay out results as one grid: rows = images, columns = (original |
     full-CLIP baseline | color | texture | shape | scene).

Cache layout (uses the existing HD-CLIP-Gen scratch):
    HF_HOME=/ssd_scratch/eshaansharma/cache/hf
First run downloads (~5-6 GB):
    - laion/CLIP-ViT-H-14-laion2B-s32B-b79K (vision + text halves; we use both)
    - h94/IP-Adapter (just ip-adapter_sd15.bin, ~400 MB; we re-use the LAION
      image encoder above instead of bundling it)
SD1.5 (runwayml/stable-diffusion-v1-5) is reused from cache, no redownload.

Run:
    python experiments/textspan_probe/run.py \\
        --output_dir experiments/textspan_probe/out \\
        --top_k 5 --steps 30 --seed 0
"""
import argparse
import os
import sys
from pathlib import Path
from typing import Dict, List, Tuple

# Default to the existing scratch cache so SD1.5 is found and downloads land there.
os.environ.setdefault("HF_HOME", "/ssd_scratch/eshaansharma/cache/hf")
os.environ.setdefault("HF_HUB_CACHE", "/ssd_scratch/eshaansharma/cache/hf/hub")

import torch
import torch.nn.functional as F
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from diffusers import StableDiffusionPipeline, DDIMScheduler
from transformers import (
    CLIPImageProcessor,
    CLIPTokenizer,
    CLIPTextModelWithProjection,
    CLIPVisionModelWithProjection,
)

sys.path.insert(0, str(Path(__file__).parent))
from prs import PRSDecomposer, select_top_heads, head_subset_embed
from probes import PROPERTY_PROBES, PROMPTS


CLIP_VITH_REPO = "laion/CLIP-ViT-H-14-laion2B-s32B-b79K"
IP_ADAPTER_REPO = "h94/IP-Adapter"
IP_ADAPTER_SUBFOLDER = "models"
IP_ADAPTER_WEIGHT = "ip-adapter_sd15.bin"
SD15_REPO = "runwayml/stable-diffusion-v1-5"


# -----------------------------------------------------------------------------
# Loaders
# -----------------------------------------------------------------------------

def load_clip_vit_h(device: torch.device, dtype: torch.dtype):
    """Load OpenCLIP ViT-H/14 (LAION) — both vision-with-projection and
    text-with-projection halves. They share the 1024-dim joint space."""
    image_encoder = CLIPVisionModelWithProjection.from_pretrained(
        CLIP_VITH_REPO, torch_dtype=dtype
    ).to(device).eval()
    text_encoder = CLIPTextModelWithProjection.from_pretrained(
        CLIP_VITH_REPO, torch_dtype=dtype
    ).to(device).eval()
    tokenizer = CLIPTokenizer.from_pretrained(CLIP_VITH_REPO)
    image_processor = CLIPImageProcessor.from_pretrained(CLIP_VITH_REPO)
    return image_encoder, text_encoder, tokenizer, image_processor


def load_pipeline(image_encoder, device: torch.device, dtype: torch.dtype) -> StableDiffusionPipeline:
    """SD 1.5 pipeline + vanilla IP-Adapter weights, with our pre-loaded ViT-H
    image encoder registered manually (so we don't re-download IP-Adapter's
    bundled image_encoder/, which is the same LAION ViT-H weights).
    """
    pipe = StableDiffusionPipeline.from_pretrained(
        SD15_REPO,
        torch_dtype=dtype,
        safety_checker=None,
        requires_safety_checker=False,
    )
    pipe.scheduler = DDIMScheduler.from_config(pipe.scheduler.config)
    pipe = pipe.to(device)

    # Load IP-Adapter weights (ImageProjModel + IP cross-attn K/V) but skip
    # downloading the bundled image_encoder folder.
    pipe.load_ip_adapter(
        IP_ADAPTER_REPO,
        subfolder=IP_ADAPTER_SUBFOLDER,
        weight_name=IP_ADAPTER_WEIGHT,
        image_encoder_folder=None,
    )
    # Default scale applied here is overridden per-call in main(); the
    # text-only column drops it to 0 then restores to args.ip_scale.
    pipe.set_ip_adapter_scale(1.0)

    # We drive `ip_adapter_image_embeds` directly, so pipe doesn't need to
    # call its own encode_image — but register the image encoder anyway in
    # case any downstream code reaches for pipe.image_encoder.
    pipe.register_modules(image_encoder=image_encoder)
    return pipe


# -----------------------------------------------------------------------------
# Property directions (in joint embedding space)
# -----------------------------------------------------------------------------

@torch.no_grad()
def encode_property_directions(
    text_encoder: CLIPTextModelWithProjection,
    tokenizer: CLIPTokenizer,
    device: torch.device,
    dtype: torch.dtype,
) -> Dict[str, torch.Tensor]:
    """For each property, encode probe sentences with OpenCLIP ViT-H text
    encoder, average the projected text_embeds, return a unit-norm direction."""
    out = {}
    for prop, texts in PROPERTY_PROBES.items():
        toks = tokenizer(texts, padding=True, truncation=True,
                         max_length=77, return_tensors="pt").to(device)
        embeds = text_encoder(**toks).text_embeds       # (N, proj_dim)
        embeds = F.normalize(embeds, dim=-1)            # unit norm before averaging
        d = embeds.mean(dim=0)
        d = F.normalize(d, dim=-1).to(dtype)
        out[prop] = d                                   # (proj_dim,)
    return out


# -----------------------------------------------------------------------------
# IP-Adapter generation from a custom CLIP image embedding
# -----------------------------------------------------------------------------

def make_ip_adapter_image_embeds(
    custom_embed: torch.Tensor,            # (1, proj_dim) — our property embed
    device: torch.device,
    dtype: torch.dtype,
) -> List[torch.Tensor]:
    """Pack into the format diffusers' `prepare_ip_adapter_image_embeds`
    expects when `ip_adapter_image_embeds` is provided directly. For vanilla
    IP-Adapter (single ImageProjection layer), the tensor is shaped
    (2, num_images=1, embed_dim=1024) where dim 0 is [negative, positive]
    chunked back into halves for CFG."""
    pos = custom_embed.to(device=device, dtype=dtype).view(1, 1, -1)   # (1, 1, D)
    neg = torch.zeros_like(pos)
    stacked = torch.cat([neg, pos], dim=0)                             # (2, 1, D)
    return [stacked]


def generate(
    pipe: StableDiffusionPipeline,
    prompt: str,
    custom_embed: torch.Tensor,
    seed: int,
    steps: int,
    guidance: float,
    dtype: torch.dtype,
) -> Image.Image:
    g = torch.Generator(device=pipe.device).manual_seed(seed)
    ip_embeds = make_ip_adapter_image_embeds(custom_embed, pipe.device, dtype)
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
# Visualization
# -----------------------------------------------------------------------------

def _slugify(s: str) -> str:
    """Filesystem-safe slug from a prompt string."""
    out = []
    for ch in s.lower():
        if ch.isalnum():
            out.append(ch)
        elif ch in " _-":
            out.append("_")
    slug = "".join(out).strip("_")
    while "__" in slug:
        slug = slug.replace("__", "_")
    return slug[:60] if slug else "untitled"


def _label(img: Image.Image, text: str) -> Image.Image:
    """Stamp a small label at the top of an image (in-place copy)."""
    img = img.copy()
    draw = ImageDraw.Draw(img)
    try:
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 18)
    except Exception:
        font = ImageFont.load_default()
    pad = 4
    bbox = draw.textbbox((0, 0), text, font=font)
    tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
    draw.rectangle([(0, 0), (tw + 2 * pad, th + 2 * pad)], fill=(0, 0, 0))
    draw.text((pad, pad), text, fill=(255, 255, 255), font=font)
    return img


def build_grid(
    rows: List[List[Image.Image]],
    col_titles: List[str],
    row_titles: List[str],
    prompt: str = "",
) -> Image.Image:
    """Stitch rows of images into a single PIL grid with column + row titles
    and an optional top header showing the SD1.5 text prompt used."""
    target = 512
    cell = (target, target)
    n_rows = len(rows)
    n_cols = len(rows[0])
    prompt_h = 36 if prompt else 0
    title_h = 32
    rowtitle_w = 110

    out_w = rowtitle_w + n_cols * cell[0]
    out_h = prompt_h + title_h + n_rows * cell[1]
    grid = Image.new("RGB", (out_w, out_h), (255, 255, 255))
    draw = ImageDraw.Draw(grid)
    try:
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 18)
        font_big = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 22)
    except Exception:
        font = ImageFont.load_default()
        font_big = font

    if prompt:
        draw.rectangle([(0, 0), (out_w, prompt_h)], fill=(30, 30, 30))
        draw.text((10, 6), f"prompt: {prompt}", fill=(255, 255, 255), font=font_big)

    for c, ct in enumerate(col_titles):
        x = rowtitle_w + c * cell[0] + 8
        draw.text((x, prompt_h + 6), ct, fill=(0, 0, 0), font=font)

    for r, row in enumerate(rows):
        ry = prompt_h + title_h + r * cell[1] + cell[1] // 2 - 10
        draw.text((6, ry), row_titles[r], fill=(0, 0, 0), font=font)
        for c, im in enumerate(row):
            im_resized = im.resize(cell, Image.LANCZOS)
            grid.paste(im_resized, (rowtitle_w + c * cell[0], prompt_h + title_h + r * cell[1]))
    return grid


# -----------------------------------------------------------------------------
# Main
# -----------------------------------------------------------------------------

def load_textspan_fit(
    path: str,
    properties: List[str],
    cap_per_property: int = 0,
) -> Tuple[Dict[str, list], Dict[str, list], List[str]]:
    """Load a paper-faithful TextSpan fit JSON (produced by
    feature_extract/probe_only.py).

    Returns:
        head_buckets:    {property: [(layer, head), ...]}                 — for logging.
        property_basis:  {property: [(layer, head, text_idx), ...]}       — used by the
                         paper-faithful projection in project_property_embed().
        text_bank:       List[str], the saved text bank (we re-encode it with the
                         current text encoder so projections live in the same
                         joint embedding space as our c_head decomposition).

    cap_per_property > 0 trims each bucket to its top-K heads ranked by
    variance_explained, then keeps only the basis triples whose head is
    in the trimmed set. 0 = keep all bucketed heads.
    """
    import json
    with open(path) as f:
        fit = json.load(f)
    head_buckets_raw = fit["head_buckets"]            # {"L_H": prop}
    head_bases = fit["head_bases"]                    # {"L_H": {variance_explained, text_indices}}
    property_basis_raw = fit["property_basis"]        # {prop: [[L, H, t], ...]}
    text_bank: List[str] = list(fit["text_bank"])

    # Bucketed (layer, head) per property, ranked by variance_explained.
    by_prop_lh: Dict[str, list] = {p: [] for p in properties}
    for key, prop in head_buckets_raw.items():
        if prop not in by_prop_lh:
            continue
        l_str, h_str = key.split("_")
        l, h = int(l_str), int(h_str)
        ve = float(head_bases.get(key, {}).get("variance_explained", 0.0))
        by_prop_lh[prop].append((l, h, ve))

    head_buckets: Dict[str, list] = {}
    kept_lh: Dict[str, set] = {}
    for p in properties:
        by_prop_lh[p].sort(key=lambda t: -t[2])
        trimmed = by_prop_lh[p] if cap_per_property <= 0 else by_prop_lh[p][:cap_per_property]
        head_buckets[p] = [(l, h) for (l, h, _ve) in trimmed]
        kept_lh[p] = set(head_buckets[p])

    # Filter property_basis to the kept heads.
    property_basis: Dict[str, list] = {}
    for p in properties:
        triples = property_basis_raw.get(p, [])
        property_basis[p] = [
            (int(l), int(h), int(t))
            for (l, h, t) in triples
            if (int(l), int(h)) in kept_lh[p]
        ]
    return head_buckets, property_basis, text_bank


@torch.no_grad()
def encode_text_bank(
    texts: List[str],
    text_encoder,
    tokenizer,
    device: torch.device,
    dtype: torch.dtype,
    chunk: int = 256,
) -> torch.Tensor:
    """Encode the saved text bank with the current (ViT-H) text encoder.
    Returns (N_texts, proj_dim) L2-normalized in `dtype`."""
    embs = []
    for i in range(0, len(texts), chunk):
        toks = tokenizer(texts[i:i+chunk], padding=True, truncation=True,
                         max_length=77, return_tensors="pt").to(device)
        e = text_encoder(**toks).text_embeds                       # (n, proj_dim)
        embs.append(F.normalize(e, dim=-1).to(dtype))
    return torch.cat(embs, dim=0)


def project_property_embed(
    contribs: torch.Tensor,                              # (L, H, B, D)
    property_basis: Dict[str, List[Tuple[int, int, int]]],
    text_embeddings: torch.Tensor,                       # (N_texts, D), L2-normalized
    full_embed: torch.Tensor,                            # (B, D), used for norm-match
    norm_match: bool = True,
) -> Dict[str, torch.Tensor]:
    """Paper-faithful projection of per-head contributions onto the
    property's text-direction subspace.

        prop_embed[p] = sum_{(l,h,t) in basis[p]}  <c_head[l,h], text[t]> * text[t]

    This filters each head's contribution down to the text-aligned part,
    which is the canonical TextSpan property representation (see
    feature_extract/textspan.py: project_c_ilh_to_properties).
    """
    L, H, B, D = contribs.shape
    out: Dict[str, torch.Tensor] = {}
    for prop, triples in property_basis.items():
        if not triples:
            out[prop] = torch.zeros(B, D, device=contribs.device, dtype=contribs.dtype)
            continue
        # Group triples by (layer, head) so we can do one batched matmul per head.
        by_lh: Dict[Tuple[int, int], List[int]] = {}
        for li, h, t_idx in triples:
            by_lh.setdefault((li, h), []).append(t_idx)
        embed = torch.zeros(B, D, device=contribs.device, dtype=contribs.dtype)
        for (li, h), idxs in by_lh.items():
            c_lh = contribs[li, h]                                  # (B, D)
            T_sub = text_embeddings[idxs]                           # (M, D)
            coefs = c_lh @ T_sub.T                                  # (B, M)
            embed = embed + coefs @ T_sub                           # (B, D)
        if norm_match:
            target = full_embed.norm(dim=-1, keepdim=True)
            cur = embed.norm(dim=-1, keepdim=True).clamp(min=1e-8)
            embed = embed * (target / cur)
        out[prop] = embed
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="data")
    ap.add_argument("--images_dir", default=None,
                    help="Override the conditioning image directory. If "
                         "unset, falls back to <data_dir>/images.")
    ap.add_argument("--output_dir", default="experiments/textspan_probe/out")
    ap.add_argument("--top_k", type=int, default=5,
                    help="Top-K heads (cosine fallback). Ignored when --textspan_fit is set.")
    ap.add_argument("--textspan_fit", default=None,
                    help="Path to a paper-faithful TextSpan fit JSON (from "
                         "feature_extract/probe_only.py). When given, head "
                         "selection uses the fit's head_buckets and is "
                         "constant across conditioning images.")
    ap.add_argument("--cap_per_property", type=int, default=8,
                    help="With --textspan_fit, cap each property's bucket to "
                         "this many heads (ranked by variance_explained). "
                         "0 = keep all bucketed heads.")
    ap.add_argument("--steps", type=int, default=30)
    ap.add_argument("--guidance", type=float, default=7.5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--ip_scale", type=float, default=0.7,
                    help="IP-Adapter scale factor for image conditioning. "
                         "1.0 = paper default, lower lets the text prompt "
                         "drive more of the generation.")
    ap.add_argument("--lighting_scale", type=float, default=None,
                    help="Override --ip_scale just for the lighting column. "
                         "Defaults to --ip_scale.")
    ap.add_argument("--norm_match", action=argparse.BooleanOptionalAction, default=True,
                    help="Rescale property embedding norm to match full CLIP embed.")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.float16 if device.type == "cuda" else torch.float32

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    images_dir = Path(args.images_dir) if args.images_dir else Path(args.data_dir) / "images"
    image_paths = sorted(images_dir.glob("*.png"))
    if not image_paths:
        raise SystemExit(f"No PNG images in {images_dir}")

    # ------------------------------------------------------------------
    # Load models
    # ------------------------------------------------------------------
    print("[1/5] Loading OpenCLIP ViT-H-14...")
    image_encoder, text_encoder, tokenizer, image_processor = load_clip_vit_h(device, dtype)

    properties = list(PROPERTY_PROBES.keys())  # color, texture, shape, scene

    # Head selection + property embed strategy:
    #   With --textspan_fit: paper-faithful path. Heads come from the fit
    #     (constant across images), property embed = projection of c_head
    #     onto the head's discovered text-direction subspace.
    #   Without: cosine fallback (per-image head ranking + raw head sum).
    fit_property_basis = None
    fit_text_embeddings = None
    if args.textspan_fit:
        print(f"[2/5] Loading TextSpan fit: {args.textspan_fit}")
        fit_buckets, fit_property_basis, fit_text_bank = load_textspan_fit(
            args.textspan_fit, properties, cap_per_property=args.cap_per_property
        )
        for p in properties:
            n_basis = len(fit_property_basis[p])
            print(f"  {p:8s} {len(fit_buckets[p]):3d} heads, {n_basis:4d} basis triples: {fit_buckets[p]}")
        print(f"[2b/5] Re-encoding text bank ({len(fit_text_bank)} prompts) with ViT-H text encoder...")
        fit_text_embeddings = encode_text_bank(
            fit_text_bank, text_encoder, tokenizer, device, dtype
        )
        directions = None
        del text_encoder
    else:
        print("[2/5] Encoding per-property text directions (cosine fallback)...")
        directions = encode_property_directions(text_encoder, tokenizer, device, dtype)
        fit_buckets = None
        del text_encoder

    if device.type == "cuda":
        torch.cuda.empty_cache()

    print("[3/5] Loading SD 1.5 + IP-Adapter (vanilla)...")
    pipe = load_pipeline(image_encoder, device, dtype)
    pipe.set_ip_adapter_scale(args.ip_scale)
    print(f"[3/5] IP-Adapter scale: {args.ip_scale}")
    decomp = PRSDecomposer(image_encoder)

    # ------------------------------------------------------------------
    # Per-image: decompose + select heads ONCE (these depend only on the
    # conditioning image, not on the SD prompt).
    # ------------------------------------------------------------------
    head_log = []
    per_image: Dict[str, dict] = {}            # name -> {pil, contribs, full_embed, selected}

    for img_path in image_paths:
        name = img_path.stem
        print(f"[4a] {name}: decomposing + selecting heads...")
        pil = Image.open(img_path).convert("RGB")
        pixel_values = image_processor(images=pil, return_tensors="pt").pixel_values
        pixel_values = pixel_values.to(device=device, dtype=dtype)
        contribs, full_embed = decomp(pixel_values)   # (L, H, 1, D), (1, D)

        selected: Dict[str, list] = {}
        if fit_buckets is not None:
            # Paper-faithful path: same heads across all images.
            for prop in properties:
                selected[prop] = list(fit_buckets[prop])
                head_log.append((name, prop, selected[prop]))
        else:
            # Cosine fallback: rerank per image.
            for prop in properties:
                top, _scores = select_top_heads(contribs, directions[prop], top_k=args.top_k)
                selected[prop] = top
                head_log.append((name, prop, top))

        per_image[name] = dict(
            pil=pil, contribs=contribs, full_embed=full_embed, selected=selected,
        )

    # ------------------------------------------------------------------
    # Per-prompt: build a grid using each image's pre-computed decomposition.
    # ------------------------------------------------------------------
    col_titles = ["conditioning", "text only", "full CLIP"] + properties

    for prompt in PROMPTS:
        slug = _slugify(prompt)
        prompt_dir = out_dir / "by_prompt" / slug
        prompt_dir.mkdir(parents=True, exist_ok=True)
        print(f"[4b] generating panel for prompt: {prompt!r}")

        rows = []
        row_titles = []
        for name, bag in per_image.items():
            pil = bag["pil"]
            contribs = bag["contribs"]
            full_embed = bag["full_embed"]
            selected = bag["selected"]

            # Text-only baseline: zero the IP scale so the IPAttnProcessor's
            # K/V additions vanish, generate, then restore to args.ip_scale.
            pipe.set_ip_adapter_scale(0.0)
            gen_text_only = generate(
                pipe, prompt, torch.zeros_like(full_embed),
                args.seed, args.steps, args.guidance, dtype,
            )
            pipe.set_ip_adapter_scale(args.ip_scale)

            gen_full = generate(pipe, prompt, full_embed,
                                args.seed, args.steps, args.guidance, dtype)

            # Property embed strategy:
            #   - With a paper-faithful fit, project c_head onto the head's
            #     discovered text-direction subspace (matches
            #     feature_extract/textspan.py:project_c_ilh_to_properties,
            #     summed over source tokens).
            #   - Otherwise, raw sum of head contributions (cosine fallback).
            # Per-property IP scale: lighting often over-conditions (the
            # subject's lighting style transfers strongly), so allow a
            # weaker scale specifically there.
            def _scale_for(prop: str) -> float:
                if prop == "lighting" and args.lighting_scale is not None:
                    return args.lighting_scale
                return args.ip_scale

            prop_imgs: Dict[str, Image.Image] = {}
            if fit_property_basis is not None:
                prop_embeds = project_property_embed(
                    contribs, fit_property_basis, fit_text_embeddings,
                    full_embed, norm_match=args.norm_match,
                )
                for prop in properties:
                    pipe.set_ip_adapter_scale(_scale_for(prop))
                    prop_imgs[prop] = generate(
                        pipe, prompt, prop_embeds[prop],
                        args.seed, args.steps, args.guidance, dtype,
                    )
            else:
                for prop in properties:
                    pipe.set_ip_adapter_scale(_scale_for(prop))
                    embed_p = head_subset_embed(
                        contribs, selected[prop], full_embed, norm_match=args.norm_match
                    )
                    prop_imgs[prop] = generate(
                        pipe, prompt, embed_p, args.seed, args.steps, args.guidance, dtype
                    )
            # Restore the global scale for the next row's text-only / full
            # generations (they explicitly set their own scales anyway, but
            # being explicit keeps the pipe state predictable).
            pipe.set_ip_adapter_scale(args.ip_scale)

            row = [pil, gen_text_only, gen_full] + [prop_imgs[p] for p in properties]
            row[0] = _label(row[0], "cond")
            row[1] = _label(row[1], "text only")
            row[2] = _label(row[2], "full")
            for i, p in enumerate(properties):
                row[3 + i] = _label(row[3 + i], p)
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
            sd.text((8, 6), f"prompt: {prompt}", fill=(255, 255, 255), font=sf)
            x = 0
            for im in row:
                strip.paste(im, (x, header_h))
                x += im.width
            strip.save(prompt_dir / f"{name}_strip.png")

        grid = build_grid(rows, col_titles, row_titles, prompt=prompt)
        grid.save(prompt_dir / "grid.png")

    # Head selection log (depends only on conditioning images, not on prompt):
    log_path = out_dir / "selected_heads.txt"
    with open(log_path, "w") as f:
        f.write(f"top_k={args.top_k}, norm_match={args.norm_match}\n\n")
        for name, prop, heads in head_log:
            f.write(f"{name:20s} {prop:8s} {heads}\n")

    print(f"Saved {len(PROMPTS)} per-prompt panels under: {out_dir / 'by_prompt'}")
    print(f"Saved head log: {log_path}")


if __name__ == "__main__":
    main()
