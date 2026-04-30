"""
Build the property-probing text bank.

Filters the paper's image_descriptions_general.txt to drop categories that
bias TextSpan basis discovery toward concepts we don't care about, then
concatenates with our property-specific supplement.

Drops:
  1. Profession listings — "An image of a [Capitalized noun]"
     (Doctor, Pilot, Software Developer, ...) — biases bucketing toward
     people/role heads.
  2. Location/country listings — "Image taken/snapped/captured/shot in X",
     "An image of [Capitalized place]", "A photo of [Capitalized place]",
     "A picture of [Capitalized place]" plus their lowercase duplicates —
     biases bucketing toward geographic heads at the expense of our
     'scene' bucket.
  3. Generic abstract stems — "Captivating ___", "Evocative ___",
     "Dynamic ___", "Ethereal ___", "Enigmatic ___", "Atmospheric ___",
     "Mystical ___", "Mesmerizing ___", "Hypnotic ___", "Whimsical ___" —
     produce near-duplicate text directions, dilute the candidate pool.

Keeps:
  - "An image of a king/face/family/dish" (lowercase noun) — concrete content
  - "A photo of food/a man/a tranquil garden" — concrete content
  - "A photo taken at twilight / in the fall / in the spring" — useful temporal markers
  - Everything else from the paper bank

Then appends data/text_descriptions/property_supplements.txt.

Usage:
    python scripts/build_probe_text_bank.py
"""

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
GENERAL = ROOT / "data/text_descriptions/image_descriptions_general.txt"
SUPPLEMENT = ROOT / "data/text_descriptions/property_supplements.txt"
OUT = ROOT / "data/text_descriptions/image_descriptions_probe.txt"


# 1. Profession: "An image of a/an [Capitalized noun phrase]"
PROFESSION_RE = re.compile(r"^An image of an? [A-Z][\w\s\-/()]*$")

# 2. Location patterns
LOCATION_PATTERNS = [
    re.compile(r"^Image (taken|snapped|captured|shot) in (the )?[A-Za-z]", re.IGNORECASE),
    re.compile(r"^An image of [A-Z][\w\s]*$"),                  # "An image of Andorra"
    re.compile(r"^(A photo|A picture) of [A-Z][\w\s]*$"),       # "A photo of Cardiff"
    re.compile(r"^(an image|a photo|a picture) of [a-z]+$"),    # lowercase duplicates
]

# 3. Generic abstract stems — first word triggers drop
GENERIC_STEMS = {
    "Captivating", "Evocative", "Ethereal", "Enigmatic",
    "Dynamic", "Atmospheric", "Mystical", "Mesmerizing",
    "Hypnotic", "Whimsical",
}


def is_profession(line: str) -> bool:
    return bool(PROFESSION_RE.match(line))


def is_location(line: str) -> bool:
    return any(p.match(line) for p in LOCATION_PATTERNS)


def is_generic_stem(line: str) -> bool:
    parts = line.split(maxsplit=1)
    return bool(parts) and parts[0] in GENERIC_STEMS


def main():
    with open(GENERAL) as f:
        lines = [ln.strip() for ln in f if ln.strip()]

    kept, dropped = [], {"profession": 0, "location": 0, "generic": 0}
    examples = {"profession": [], "location": [], "generic": []}
    for ln in lines:
        if is_profession(ln):
            dropped["profession"] += 1
            if len(examples["profession"]) < 3:
                examples["profession"].append(ln)
            continue
        if is_location(ln):
            dropped["location"] += 1
            if len(examples["location"]) < 3:
                examples["location"].append(ln)
            continue
        if is_generic_stem(ln):
            dropped["generic"] += 1
            if len(examples["generic"]) < 3:
                examples["generic"].append(ln)
            continue
        kept.append(ln)

    with open(SUPPLEMENT) as f:
        supplement = [ln.strip() for ln in f if ln.strip()]

    final = kept + supplement
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT, "w") as f:
        f.write("\n".join(final) + "\n")

    print(f"Original bank:   {len(lines):>5} lines")
    for cat in ("profession", "location", "generic"):
        print(f"Dropped ({cat}): {dropped[cat]:>5}   e.g. {examples[cat]}")
    print(f"Kept from bank:  {len(kept):>5} lines")
    print(f"Supplement:      {len(supplement):>5} lines")
    print(f"Final probe bank:{len(final):>5} lines -> {OUT}")


if __name__ == "__main__":
    main()
