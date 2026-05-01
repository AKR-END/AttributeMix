"""Build a curated conditioning-image set for the K=3 probe by downloading
from Wikimedia Commons (CC / public-domain).

Output layout (data/images_K3/):
    shape_cube.png       — single red die                            (Cube, isolated)
    shape_sphere.png     — Gravity Probe B fused-quartz gyroscope    (Sphere, isolated)
    shape_pyramid.png    — Pyramid of Khafre                         (Pyramid)
    color_red.png        — copy of data/images/red_flower.png
    color_green.png      — copy of data/images/green_flower.png
    color_blue.png       — copy of data/images/blue_flower.png
    light_golden.png     — Bangkok skyline at golden hour            (warm sunset)
    light_chiaroscuro.png— Caravaggio's "Calling of Saint Matthew"   (high-contrast sidelight)
    light_neon.png       — Broadway & Times Square at night          (neon glow)

Each image is center-cropped to a square and resized to 512x512.

No GPU, no model load. Run on a login node:
    python experiments/textspan_probe/build_probe_images.py
"""
import argparse
import shutil
import urllib.request
from pathlib import Path
from typing import Dict, List, Tuple

from PIL import Image


# (filename_stem, source URL on upload.wikimedia.org)
WIKIMEDIA_DOWNLOADS: List[Tuple[str, str]] = [
    # --- Shape: distinct geometric forms, isolated subject ---
    # Rubik's cube — clean cubic geometry, isolated against plain background
    # (replaces the earlier red die which was small + spotted).
    ("shape_cube",
     "https://upload.wikimedia.org/wikipedia/commons/thumb/6/61/"
     "Rubiks_cube_solved.jpg/600px-Rubiks_cube_solved.jpg"),
    # The Blue Marble (Apollo 17) — fully-illuminated Earth on black
    # space. Cleanest isolated sphere we'll find on Wikimedia and public
    # domain (NASA). Replaces the busier Gravity Probe B sphere photo.
    ("shape_sphere",
     "https://upload.wikimedia.org/wikipedia/commons/thumb/7/70/"
     "The_Blue_Marble%2C_AS17-148-22727.jpg/"
     "600px-The_Blue_Marble%2C_AS17-148-22727.jpg"),
    ("shape_pyramid",
     "https://upload.wikimedia.org/wikipedia/commons/thumb/c/c2/"
     "01_khafre_north.jpg/600px-01_khafre_north.jpg"),

    # --- Lighting: 6 distinct conditions covering indoor / outdoor /
    # warm / cool / dramatic / specular / theatrical / natural. The
    # subjects vary on purpose — the lighting head should latch onto the
    # illumination style, not the object class.
    ("light_golden",         # outdoor, warm sunset
     "https://upload.wikimedia.org/wikipedia/commons/thumb/f/f6/"
     "Bangkok_skytrain_sunset.jpg/600px-Bangkok_skytrain_sunset.jpg"),
    ("light_chiaroscuro",    # painted high-contrast sidelight (dramatic)
     "https://upload.wikimedia.org/wikipedia/commons/thumb/5/59/"
     "Caravaggio_%E2%80%94_The_Calling_of_Saint_Matthew.jpg/"
     "600px-Caravaggio_%E2%80%94_The_Calling_of_Saint_Matthew.jpg"),
    ("light_neon",           # outdoor, vibrant neon nightscape
     "https://upload.wikimedia.org/wikipedia/commons/thumb/1/12/"
     "Broadway_and_Times_Square_by_night.jpg/600px-Broadway_and_Times_Square_by_night.jpg"),
    ("light_candlelit",      # indoor, warm intimate candle (de La Tour)
     "https://upload.wikimedia.org/wikipedia/commons/thumb/2/29/"
     "Georges_de_La_Tour_009.jpg/600px-Georges_de_La_Tour_009.jpg"),
    ("light_stage",          # indoor, theatrical colored spotlights
     "https://upload.wikimedia.org/wikipedia/commons/thumb/a/a4/"
     "Osamason_at_Majestic_Theatre%2C_Detroit%2C_MI_-_April_13th%2C_2025.jpg/"
     "600px-Osamason_at_Majestic_Theatre%2C_Detroit%2C_MI_-_April_13th%2C_2025.jpg"),
    ("light_specular",       # specular highlights on rendered spheres
     "https://upload.wikimedia.org/wikipedia/commons/c/cd/Specular_highlight.jpg"),
]

# Filenames in data/images/ to copy over for the color axis.
COLOR_COPIES: Dict[str, str] = {
    "color_red":   "red_flower.png",
    "color_green": "green_flower.png",
    "color_blue":  "blue_flower.png",
}


def center_crop_square(img: Image.Image) -> Image.Image:
    w, h = img.size
    side = min(w, h)
    left = (w - side) // 2
    top = (h - side) // 2
    return img.crop((left, top, left + side, top + side))


def to_original_wikimedia_url(url: str) -> str:
    """Convert a `/wikipedia/commons/thumb/<a>/<ab>/<file>/<N>px-<file>` URL
    to its original `/wikipedia/commons/<a>/<ab>/<file>` form. Wikimedia
    no longer serves the thumb URLs to non-API clients (HTTP 400 with a
    pointer to the MediaWiki thumbnail API). The original is fine — we
    downscale ourselves with PIL anyway."""
    if "/wikipedia/commons/thumb/" not in url:
        return url
    head, tail = url.split("/wikipedia/commons/thumb/", 1)
    parts = tail.split("/")
    # Expected: [a, ab, filename, "Npx-filename"]; drop the size segment.
    if len(parts) >= 4:
        return f"{head}/wikipedia/commons/{parts[0]}/{parts[1]}/{parts[2]}"
    return url


def fetch_and_save(url: str, dst: Path, target_size: int) -> None:
    """Download image from upload.wikimedia.org, center-crop to square,
    resize to target_size, save as PNG."""
    real_url = to_original_wikimedia_url(url)
    req = urllib.request.Request(
        real_url,
        # Wikimedia's robot policy requires identifiable User-Agent with
        # contact info. A plain script UA gets a 400.
        headers={
            "User-Agent": "HD-CLIP-Gen/0.1 build_probe_images.py "
                          "(github.com/SinisterLlamma)",
        },
    )
    tmp = dst.with_suffix(".tmp")
    with urllib.request.urlopen(req, timeout=60) as r, open(tmp, "wb") as f:
        shutil.copyfileobj(r, f)
    img = Image.open(tmp).convert("RGB")
    tmp.unlink()
    img = center_crop_square(img)
    img = img.resize((target_size, target_size), Image.LANCZOS)
    img.save(dst, format="PNG")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source_images_dir", default="data/images",
                    help="Where to copy color flowers from.")
    ap.add_argument("--output_dir", default="data/images_K3")
    ap.add_argument("--size", type=int, default=512,
                    help="Square output edge length in pixels.")
    args = ap.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    src_dir = Path(args.source_images_dir)

    # 1. Color: copy existing flowers (already 512x-ish).
    print(f"[1/2] Copying color images from {src_dir} -> {out_dir}")
    for stem, src_name in COLOR_COPIES.items():
        src = src_dir / src_name
        dst = out_dir / f"{stem}.png"
        if not src.exists():
            print(f"  WARN: {src} missing, skipping.")
            continue
        # Re-load and center-crop-square to match the geometry of the
        # downloaded ones, so the grid cells line up cleanly.
        img = Image.open(src).convert("RGB")
        img = center_crop_square(img).resize((args.size, args.size), Image.LANCZOS)
        img.save(dst, format="PNG")
        print(f"  {dst.name}")

    # 2. Wikimedia downloads.
    print(f"[2/2] Fetching {len(WIKIMEDIA_DOWNLOADS)} images from Wikimedia Commons")
    for stem, url in WIKIMEDIA_DOWNLOADS:
        dst = out_dir / f"{stem}.png"
        if dst.exists():
            print(f"  {dst.name}: already exists, skipping (delete to re-download).")
            continue
        try:
            fetch_and_save(url, dst, args.size)
            print(f"  {dst.name}")
        except Exception as e:
            print(f"  FAIL {dst.name}: {e}")

    n = len(list(out_dir.glob("*.png")))
    print(f"Done. {n} PNGs in {out_dir}")


if __name__ == "__main__":
    main()
