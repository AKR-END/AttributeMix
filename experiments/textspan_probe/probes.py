"""Text probe sets per property + SD prompts.

K=3 properties matching training/configs/paper_baseline.yaml: the subset
that empirically decouples best on M2 features (shape / color / lighting).

PROPERTY_PROBES is only used in the cosine-fallback head-selection path.
When --textspan_fit is supplied, the paper-faithful basis from
feature_extract/probe_only.py drives selection instead — these probes
become unused but the dict keys still set the column order in the grid.
"""

PROPERTY_PROBES = {
    "shape": [
        "a round object",
        "a square object",
        "a triangular object",
        "a flat object",
        "a tall thin object",
        "a wide flat object",
        "a curved shape",
        "an angular shape",
        "a spherical object",
        "a cylindrical object",
        "a pointed shape",
        "a flower shape",
        "a leaf shape",
        "an organic shape",
        "a geometric shape",
    ],
    "color": [
        "a vivid red object",
        "a bright blue object",
        "a deep green object",
        "a yellow object",
        "a pink object",
        "a purple object",
        "an orange object",
        "a black object",
        "a white object",
        "a saturated color",
        "a pastel color",
        "a colorful object",
        "a monochrome scene",
        "a rainbow gradient",
        "warm color tones",
    ],
    "lighting": [
        "bright daylight",
        "soft natural light",
        "overcast diffuse lighting",
        "harsh midday sun",
        "golden hour glow",
        "sunset lighting",
        "twilight lighting",
        "moonlit night",
        "candlelit interior",
        "neon-lit scene",
        "dramatic chiaroscuro lighting",
        "high-contrast lighting",
        "low-key lighting",
        "backlit silhouette",
        "studio softbox lighting",
    ],
}


# SD1.5 *text* prompts. Same per-row prompt is used across all generation
# columns; each prompt produces its own panel grid. Subjects are
# deliberately neutral so any color / lighting / shape that an IP-Adapter
# property column injects becomes visually obvious.
PROMPTS = [
    "a vase on a kitchen counter",
    "a teddy bear sitting on a chair",
    "a sports car parked on a street",
    "a portrait of a person",
]
