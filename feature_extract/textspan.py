"""
Paper-faithful TextSpan (Gandelsman et al. 2024, Section 4.1).

For each (layer, head) we run greedy orthogonal text-direction selection
over a matrix M_{l,h} in R^{N_images x d'} whose rows are c_head^{l,h}
(the head's contribution to the CLS token's final embedding), with text
candidates drawn from the paper's general bank
(text_descriptions/image_descriptions_general.txt, 3497 prompts).

Bucket assignment maps discovered head roles to {shape, color, texture,
scene}. Defaults match Table 2 of the paper:

    shape   <- (22, 1)             "Shapes"
    color   <- (22, 11)            "Colors"
    texture <- (23, 12)            "Textures"
    scene   <- (22, 2), (21, 11)   "Locations" / "Geo-locations"

Optional richer mode (`include_keyword_matched=True`) also classifies any
other head whose top-K discovered prompts strongly match a bucket's
keyword list. This trades strict Table-2 fidelity for higher coverage.
"""

import json
import torch
import torch.nn.functional as F
import open_clip
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple  # noqa: F401

from .extractor import CLSContributionExtractor, ExtractionConfig


# Table 2 (page 5) head -> property assignments for ViT-L/14.
# Each tuple is (layer_idx, head_idx).
# Properties without paper anchors get an empty list and rely entirely on
# semantic bucketing.
PAPER_TABLE2_ANCHORS: Dict[str, List[Tuple[int, int]]] = {
    "shape":       [(22, 1)],
    "color":       [(22, 11)],
    "scene":       [(22, 2), (21, 11)],
    "style":       [],
    "lighting":    [],
    "composition": [],
    "count":       [],
    "size":        [],
}


# Per-bucket anchor phrases for semantic bucketing. Each phrase is taken
# verbatim from the paper's general text bank (image_descriptions_general.txt)
# so its CLIP text embedding is exactly one of the candidate directions
# TextSpan could have selected. ~18 phrases per bucket; we average their
# embeddings to form a property centroid in 768-d shared CLIP space.
PROPERTY_ANCHOR_PHRASES: Dict[str, List[str]] = {
    "shape": [
        # geometric forms
        "abstract geometric shapes",
        "An equilateral triangle",
        "An isosceles triangle",
        "A rectangle",
        "A polygon",
        "A square",
        "A sphere",
        "A cube",
        "A cylinder",
        "A hexagon",
        "A spiral",
        "An oval",
        "A semicircular arch",
        "A heart shape",
        "A teardrop shape",
        "A silhouette",
        "A geometric tessellation",
        "Bold geometric shapes",
        # organic forms
        "A curvilinear shape",
        "A folded paper shape",
        "A freeform organic shape",
        "Organic shapes",
        "A lightning bolt shape",
    ],
    "color": [
        "Image with a red color",
        "Image with a blue color",
        "Image with a green color",
        "Image with a yellow color",
        "Image with a orange color",
        "Image with a purple color",
        "Image with a pink color",
        "Image with a brown color",
        "Image with a black color",
        "Image with a white color",
        "A gold color",
        "A silver color",
        "A grey color",
        "Image with a pastel color",
        "Image with a vibrant color",
        "Image with a muted color palette",
        "Image with a warm color palette",
        "Image with a cool color palette",
    ],
    "scene": [
        # outdoor
        "An image of a cityscape",
        "An image of a countryside",
        "An image of a coastal area",
        "An image of an island",
        "An image of an urban skyline",
        "An image of a mountain range",
        "An image of a desert oasis",
        "An image of a farmland",
        "An image of a landscape",
        "An image of a desert",
        "An image of a mountain",
        "An image of a bay",
        "An image of a coral reef",
        "An image of an ocean coastline",
        "An image of a hamlet",
        "An image of a town",
        "An image of a snowy landscape",
        "An image of a forest",
        "An image of a garden",
        # interior
        "An image of an interior of a room",
        "Indoor environment",
        "Indoor setting",
        "Cozy interiors",
        "Cozy living room ambiance",
        "Grand cathedral interior",
        "Photograph taken in a cafe",
        "Photo taken in a museum",
        "Warm and cozy indoor scene",
    ],
    "style": [
        # painting media
        "An oil painting",
        "A watercolor painting",
        "An acrylic painting",
        "A gouache painting",
        # drawing media
        "A pencil sketch",
        "A charcoal drawing",
        "An ink drawing",
        "A pastel drawing",
        # digital / rendered
        "A digital illustration",
        "A 3D render",
        "A vector illustration",
        "A pixel art image",
        "A low-poly render",
        # photographic
        "A photograph",
        "A black and white photograph",
        "A film still",
        "A polaroid photograph",
        # genre / movements
        "An impressionist painting",
        "A surrealist artwork",
        "A pop art illustration",
        "A minimalist illustration",
        "A renaissance painting",
        # other media
        "A comic book panel",
        "An anime drawing",
        "A stained glass artwork",
        "A mosaic",
        "A vintage poster",
        "Graffiti street art",
    ],
    "lighting": [
        # natural daytime
        "Bright daylight",
        "Soft natural light",
        "Overcast diffuse lighting",
        "Harsh midday sun",
        # golden / sunset / dusk
        "Golden hour glow",
        "Sunset lighting",
        "Twilight lighting",
        "Dawn lighting",
        # night / moon
        "Moonlit night",
        "Starlit night sky",
        "Dim ambient lighting",
        # artificial
        "Neon-lit scene",
        "Candlelit interior",
        "Warm tungsten lighting",
        "Cool fluorescent lighting",
        "Stage spotlights",
        # dramatic
        "Dramatic chiaroscuro lighting",
        "High-contrast lighting",
        "Low-key lighting",
        "High-key bright lighting",
        "Backlit silhouette",
        "Rim lighting",
        # specialty
        "Underwater bluish lighting",
        "Fire-lit warm tones",
        "Studio softbox lighting",
    ],
    "composition": [
        # shot distance
        "An extreme close-up shot",
        "A close-up portrait",
        "A medium shot",
        "A wide-angle landscape shot",
        "A long-distance telephoto shot",
        # camera angle
        "An aerial drone view",
        "A top-down flat-lay",
        "A low-angle ground shot",
        "A high-angle bird's-eye view",
        "A first-person POV",
        "An over-the-shoulder shot",
        "A tilted Dutch-angle shot",
        # framing rules
        "A centered subject composition",
        "A rule-of-thirds composition",
        "A symmetrical composition",
        "An asymmetrical composition",
        "A leading-lines composition",
        "A frame-within-frame composition",
        # lens / orientation
        "A panoramic vista",
        "A vertical portrait orientation",
        "A horizontal landscape orientation",
        "A fisheye lens distortion",
        # density
        "A minimal negative-space layout",
        "A bustling crowded composition",
        "A subject filling the frame",
        "A subject dwarfed by surroundings",
    ],
    "count": [
        # singular / pair / few
        "A single object",
        "A lone figure",
        "An empty scene",
        "A pair of objects",
        "Two figures together",
        "Three objects",
        "A trio of figures",
        "A few scattered items",
        "Several objects in view",
        # small group
        "A small group of people",
        "A handful of items",
        "A pile of objects",
        "A row of identical items",
        "A stack of books",
        # larger group / many
        "A dozen objects",
        "Many objects scattered around",
        "Dozens of items",
        # crowd / collective nouns
        "A crowd of people",
        "A flock of birds",
        "A herd of animals",
        "A swarm of insects",
        "A forest of trees",
        "A field of flowers",
        "A cluster of stars",
        "A bustling crowd of pedestrians",
    ],
    "size": [
        # tiny
        "A microscopic detail",
        "A tiny insect",
        "A miniature model",
        "A doll-sized object",
        "A petite figure",
        # small / handheld
        "A small handheld item",
        "A compact object",
        "A pocket-sized item",
        # medium / human-scale
        "A life-sized figure",
        "A medium-sized object",
        # large
        "A large object",
        "An oversized prop",
        "A towering figure",
        # huge / structural
        "A huge structure",
        "A massive monument",
        "A towering skyscraper",
        "A colossal building",
        "A gigantic creature",
        # enormous / vast
        "An enormous landscape",
        "An immense ocean",
        "A vast open expanse",
        "A sprawling cityscape",
        # relative framing
        "A small subject in a large environment",
        "A subject filling the entire frame",
        "A dwarfed figure beside a giant structure",
    ],
}


# Keyword rules for the optional auto-bucket extension. Heads not in the
# Table 2 anchors are bucketed by majority vote over their top-K discovered
# prompts when at least `min_matches` of those prompts contain a keyword.
KEYWORD_RULES: Dict[str, List[str]] = {
    "shape": [
        "shape", "round", "square", "triangular", "rectangular",
        "elongated", "curved", "circular", "spherical", "cylindrical",
        "angular", "geometric", "outline", "silhouette", "contour",
        "arch", "oval", "isosceles", "semicircular", "spiral",
        "pointy", "wavy", "zigzag", "star",
    ],
    "color": [
        "color", "red", "blue", "green", "yellow", "white", "black",
        "pink", "purple", "orange", "brown", "gray", "golden",
        "silver", "teal", "maroon", "beige", "monochrome", "colorful",
        "pastel", "vivid", "saturated", "muted", "warm", "cool",
        "neon", "tone", "hue", "tinted", "shaded",
    ],
    "texture": [
        "texture", "rough", "smooth", "glossy", "matte", "metallic",
        "wooden", "fabric", "stone", "leather", "furry", "bumpy",
        "grainy", "woven", "knitted", "checkered", "cracked",
        "rusty", "polished", "translucent", "reflective", "frosted",
        "sandy", "feathered", "scaly", "porous", "ribbed", "velvety",
        "pattern", "material", "surface",
    ],
    "scene": [
        "indoor", "outdoor", "landscape", "cityscape", "background",
        "scenery", "environment", "view", "scene", "perspective",
        "interior", "exterior", "location", "country", "city",
        "mountain", "ocean", "forest", "desert", "park", "studio",
        "lake", "beach", "urban", "rural", "subway", "factory",
        "alberta", "cyprus", "seoul", "rio", "brazil", "boating",
    ],
}


@dataclass
class TextSpanConfig:
    text_bank_path: str = "data/text_descriptions/image_descriptions_general.txt"
    property_names: List[str] = field(
        default_factory=lambda: ["shape", "color", "texture", "scene"]
    )
    max_basis_per_head: int = 20
    # Bucketing strategy for non-anchor heads:
    #   "anchors_only": only the ~5 Table-2 heads contribute (strict paper fidelity)
    #   "keyword":      keyword-matching against KEYWORD_RULES (lexical, brittle)
    #   "semantic":     CLIP-text-embedding similarity to PROPERTY_ANCHOR_PHRASES
    #                   centroids (recommended; richer coverage)
    bucket_method: str = "semantic"
    semantic_top_k: int = 5
    semantic_min_similarity: float = 0.20
    # Require the best property's similarity to beat the runner-up's by at
    # least this margin; otherwise the head is ambiguous and goes to 'ignore'.
    semantic_margin: float = 0.05
    # Optional per-property head-count cap. Counts include Table 2 anchors;
    # excess non-anchor heads (lowest similarity to the property centroid)
    # are demoted to 'ignore'. Properties not listed are uncapped. Used to
    # rebalance buckets when one property over-collects on real data.
    max_heads_per_property: Optional[Dict[str, int]] = None
    # Legacy keyword controls (only used when bucket_method == "keyword").
    include_keyword_matched: bool = True
    keyword_top_k: int = 5
    keyword_min_matches: int = 3
    device: str = "cuda"


class PaperTextSpan:
    """Per-(layer, head) greedy orthogonal text-direction selection on
    c_head^{l,h}, then bucket assignment to property groups."""

    def __init__(
        self,
        ext_config: ExtractionConfig,
        ts_config: TextSpanConfig,
    ):
        self.ext_config = ext_config
        self.ts_config = ts_config
        self.device = ts_config.device

        # Full CLIP for the text encoder (visual is already inside the extractor).
        model, _, self.preprocess = open_clip.create_model_and_transforms(
            ext_config.model_name, pretrained=ext_config.pretrained
        )
        self.model = model.to(self.device).eval()
        self.tokenizer = open_clip.get_tokenizer(ext_config.model_name)

        self.extractor = CLSContributionExtractor(ext_config)

        self.text_bank: List[str] = self._load_text_bank()
        self.text_embeddings = self._encode_text_bank()  # (N_texts, d') L2-normalized

    def _load_text_bank(self) -> List[str]:
        path = Path(self.ts_config.text_bank_path)
        if not path.exists():
            raise FileNotFoundError(
                f"Text bank not found at {path}. Download from "
                "https://github.com/yossigandelsman/clip_text_span/tree/main/"
                "text_descriptions"
            )
        with open(path) as f:
            lines = [ln.strip() for ln in f if ln.strip()]
        return lines

    @torch.no_grad()
    def _encode_text_bank(self) -> torch.Tensor:
        # Batch tokenize+encode to cap memory on 3.5k prompts.
        chunk = 512
        all_embs = []
        for i in range(0, len(self.text_bank), chunk):
            tok = self.tokenizer(self.text_bank[i : i + chunk]).to(self.device)
            embs = self.model.encode_text(tok)
            all_embs.append(F.normalize(embs, dim=-1))
        return torch.cat(all_embs, dim=0)  # (N_texts, d')

    @torch.no_grad()
    def _collect_chead_matrices(
        self, probe_images: torch.Tensor, batch_size: int
    ) -> Dict[Tuple[int, int], torch.Tensor]:
        """Build M_{l,h} in (N_probe, d') for each (l, h). Rows are
        c_head^{l,h} per image, in shared CLIP space, NOT L2-normalized
        (TextSpan scores by squared inner product, which is variance-like)."""
        N = probe_images.shape[0]
        d_shared = self.extractor.embed_dim_shared
        layers = self.extractor.target_layers
        H = self.extractor.num_heads

        head_mats: Dict[Tuple[int, int], torch.Tensor] = {
            (li, h): torch.empty(N, d_shared) for li in layers for h in range(H)
        }

        cursor = 0
        for i in range(0, N, batch_size):
            batch = probe_images[i : i + batch_size].to(self.device)
            chead = self.extractor.extract_c_head(batch)  # {layer: (B, H, d')}
            B = batch.shape[0]
            for li in layers:
                v = chead[f"layer_{li}"].float().cpu()  # (B, H, d')
                for h in range(H):
                    head_mats[(li, h)][cursor : cursor + B] = v[:, h]
            cursor += B

        return head_mats

    @torch.no_grad()
    def discover_head_bases(
        self, probe_images: torch.Tensor, batch_size: int = 32
    ) -> Dict[Tuple[int, int], dict]:
        """Run TextSpan greedy selection per head. Returns:
            {(layer, head): {
                "text_indices":  [int, ...] of length <= max_basis_per_head,
                "variance_explained": float in [0, 1],
            }}
        """
        T = self.text_embeddings.cpu()                          # (N_texts, d')
        head_mats = self._collect_chead_matrices(probe_images, batch_size)

        out: Dict[Tuple[int, int], dict] = {}
        for (li, h), M in head_mats.items():
            total_var = float((M ** 2).sum().item()) + 1e-12
            residual = M.clone()
            selected: List[int] = []
            used = set()

            for _ in range(self.ts_config.max_basis_per_head):
                # Variance-explained-style score per candidate text direction.
                # T is L2-normalized, so (residual @ t)^2 summed over images
                # equals the variance of the residual along direction t.
                scores = ((residual @ T.T) ** 2).sum(dim=0)     # (N_texts,)
                for u in used:
                    scores[u] = -1.0
                best = int(scores.argmax().item())
                if scores[best].item() <= 0:
                    break
                selected.append(best)
                used.add(best)

                # Remove the component along t from the residual (Gram-Schmidt).
                t = T[best]
                coef = residual @ t                             # (N,)
                residual = residual - coef.unsqueeze(-1) * t.unsqueeze(0)

            ve = 1.0 - float((residual ** 2).sum().item()) / total_var
            out[(li, h)] = {"text_indices": selected, "variance_explained": ve}

        return out

    def assign_buckets(
        self,
        head_bases: Dict[Tuple[int, int], dict],
    ) -> Dict[Tuple[int, int], str]:
        """Assign each discovered head to a property bucket (or 'ignore').

        Anchors from PAPER_TABLE2_ANCHORS always win. For non-anchor heads,
        dispatches on ts_config.bucket_method:
            "anchors_only" -> 'ignore'
            "keyword"      -> KEYWORD_RULES match on top-K discovered prompts
            "semantic"     -> CLIP-text-embedding cosine similarity to
                              PROPERTY_ANCHOR_PHRASES centroids
        """
        anchors = {
            (l, h): prop
            for prop, lst in PAPER_TABLE2_ANCHORS.items()
            for (l, h) in lst
            if prop in self.ts_config.property_names
        }

        method = self.ts_config.bucket_method
        if method == "anchors_only" or (
            method == "keyword" and not self.ts_config.include_keyword_matched
        ):
            return {
                key: anchors.get(key, "ignore") for key in head_bases
            }
        if method == "keyword":
            return self._keyword_bucket(head_bases, anchors)
        if method == "semantic":
            return self._semantic_bucket(head_bases, anchors)
        raise ValueError(
            f"Unknown bucket_method={method!r}. "
            "Expected 'anchors_only', 'keyword', or 'semantic'."
        )

    def _keyword_bucket(
        self,
        head_bases: Dict[Tuple[int, int], dict],
        anchors: Dict[Tuple[int, int], str],
    ) -> Dict[Tuple[int, int], str]:
        buckets: Dict[Tuple[int, int], str] = {}
        for key, basis in head_bases.items():
            if key in anchors:
                buckets[key] = anchors[key]
                continue
            top_idxs = basis["text_indices"][: self.ts_config.keyword_top_k]
            top_prompts = [self.text_bank[i].lower() for i in top_idxs]
            counts = {p: 0 for p in self.ts_config.property_names}
            for prop in self.ts_config.property_names:
                kws = KEYWORD_RULES.get(prop, [])
                for prompt in top_prompts:
                    if any(kw in prompt for kw in kws):
                        counts[prop] += 1
            best_prop = max(counts, key=counts.get)
            if counts[best_prop] >= self.ts_config.keyword_min_matches:
                buckets[key] = best_prop
            else:
                buckets[key] = "ignore"
        return buckets

    @torch.no_grad()
    def _semantic_bucket(
        self,
        head_bases: Dict[Tuple[int, int], dict],
        anchors: Dict[Tuple[int, int], str],
    ) -> Dict[Tuple[int, int], str]:
        """Bucket non-anchor heads by mean-centered cosine similarity to
        per-property anchor centroids.

        Mean-centering rationale: CLIP text embeddings of natural-language
        phrases share a strong "image description" common direction. If
        we compare raw centroids, any phrase that resembles "An image of
        …" tends to win regardless of property — empirically this
        collapses most heads into 'scene' under random probing. We
        subtract the mean of all anchor centroids to remove that shared
        component before computing similarity.
        """
        prop_order = list(self.ts_config.property_names)

        per_prop_centroid: Dict[str, torch.Tensor] = {}
        for prop in prop_order:
            phrases = PROPERTY_ANCHOR_PHRASES.get(prop, [])
            if not phrases:
                continue
            tok = self.tokenizer(phrases).to(self.device)
            embs = self.model.encode_text(tok)
            embs = F.normalize(embs, dim=-1)
            per_prop_centroid[prop] = embs.mean(dim=0)        # (d',) raw mean

        if not per_prop_centroid:
            return {key: anchors.get(key, "ignore") for key in head_bases}

        global_mean = torch.stack(list(per_prop_centroid.values())).mean(dim=0)
        valid_props = list(per_prop_centroid.keys())
        centroid_tensor = torch.stack(
            [F.normalize(per_prop_centroid[p] - global_mean, dim=0)
             for p in valid_props]
        ).cpu()                                               # (P, d')

        text_bank_embs = self.text_embeddings.cpu()           # (N_texts, d')
        global_mean_cpu = global_mean.cpu()

        # Per-head similarity to every property centroid; needed below for
        # the head-cap step.
        head_sims: Dict[Tuple[int, int], Dict[str, float]] = {}

        buckets: Dict[Tuple[int, int], str] = {}
        for key, basis in head_bases.items():
            if key in anchors:
                buckets[key] = anchors[key]
                continue
            top_k = min(self.ts_config.semantic_top_k, len(basis["text_indices"]))
            if top_k == 0:
                buckets[key] = "ignore"
                continue
            top_idxs = basis["text_indices"][:top_k]
            head_embs = text_bank_embs[top_idxs]              # (top_k, d')
            head_centroid = head_embs.mean(dim=0) - global_mean_cpu
            head_centroid = F.normalize(head_centroid, dim=0)
            sims = (centroid_tensor @ head_centroid)          # (P,)
            head_sims[key] = {p: float(sims[i]) for i, p in enumerate(valid_props)}

            top2 = torch.topk(sims, k=min(2, sims.numel()))
            best_sim = float(top2.values[0])
            second_sim = float(top2.values[1]) if sims.numel() > 1 else 0.0
            if best_sim < self.ts_config.semantic_min_similarity:
                buckets[key] = "ignore"
            elif (best_sim - second_sim) < self.ts_config.semantic_margin:
                buckets[key] = "ignore"
            else:
                buckets[key] = valid_props[int(top2.indices[0])]

        # Apply per-property head caps. Anchors are always retained; only
        # non-anchor (semantic-matched) heads are pruned.
        caps = self.ts_config.max_heads_per_property or {}
        for prop, cap in caps.items():
            if prop not in valid_props:
                continue
            anchor_heads = [k for k, p in buckets.items() if p == prop and k in anchors]
            semantic_heads = [
                k for k, p in buckets.items() if p == prop and k not in anchors
            ]
            n_remaining = max(0, int(cap) - len(anchor_heads))
            if len(semantic_heads) <= n_remaining:
                continue
            semantic_heads.sort(
                key=lambda k: head_sims.get(k, {}).get(prop, -1.0), reverse=True
            )
            keep = set(semantic_heads[:n_remaining])
            for k in semantic_heads:
                if k not in keep:
                    buckets[k] = "ignore"
        return buckets

    def build_property_basis(
        self,
        head_bases: Dict[Tuple[int, int], dict],
        head_buckets: Dict[Tuple[int, int], str],
    ) -> Dict[str, List[Tuple[int, int, int]]]:
        """For each property, list (layer, head, text_idx) triples that
        contribute to it. Used downstream by property-map projection."""
        out: Dict[str, List[Tuple[int, int, int]]] = {
            p: [] for p in self.ts_config.property_names
        }
        for (li, h), basis in head_bases.items():
            prop = head_buckets.get((li, h), "ignore")
            if prop not in out:
                continue
            for t_idx in basis["text_indices"]:
                out[prop].append((li, h, int(t_idx)))
        return out

    def fit(
        self, probe_images: torch.Tensor, batch_size: int = 32
    ) -> dict:
        """End-to-end: discover bases, assign buckets, build property basis.
        Returns a dict suitable for save() / use by extract_features."""
        head_bases = self.discover_head_bases(probe_images, batch_size)
        head_buckets = self.assign_buckets(head_bases)
        property_basis = self.build_property_basis(head_bases, head_buckets)
        return {
            "head_bases": head_bases,
            "head_buckets": head_buckets,
            "property_basis": property_basis,
            "text_bank": self.text_bank,
            "config": {
                "model_name": self.ext_config.model_name,
                "pretrained": self.ext_config.pretrained,
                "target_layers": self.extractor.target_layers,
                "num_heads": self.extractor.num_heads,
                "embed_dim_shared": self.extractor.embed_dim_shared,
                "property_names": self.ts_config.property_names,
                "max_basis_per_head": self.ts_config.max_basis_per_head,
                "include_keyword_matched": self.ts_config.include_keyword_matched,
            },
        }

    def save(self, fit_result: dict, path: str) -> None:
        head_bases_ser = {
            f"{li}_{h}": {
                "text_indices": [int(t) for t in v["text_indices"]],
                "variance_explained": float(v["variance_explained"]),
            }
            for (li, h), v in fit_result["head_bases"].items()
        }
        head_buckets_ser = {
            f"{li}_{h}": prop
            for (li, h), prop in fit_result["head_buckets"].items()
        }
        property_basis_ser = {
            p: [[int(li), int(h), int(t)] for (li, h, t) in trips]
            for p, trips in fit_result["property_basis"].items()
        }
        payload = {
            "head_bases": head_bases_ser,
            "head_buckets": head_buckets_ser,
            "property_basis": property_basis_ser,
            "text_bank": fit_result["text_bank"],
            "config": fit_result["config"],
        }
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w") as f:
            json.dump(payload, f, indent=2)

    @staticmethod
    def load(path: str) -> dict:
        with open(path) as f:
            data = json.load(f)
        data["head_bases"] = {
            tuple(int(x) for x in k.split("_")): {
                "text_indices": [int(t) for t in v["text_indices"]],
                "variance_explained": float(v["variance_explained"]),
            }
            for k, v in data["head_bases"].items()
        }
        data["head_buckets"] = {
            tuple(int(x) for x in k.split("_")): prop
            for k, prop in data["head_buckets"].items()
        }
        data["property_basis"] = {
            p: [tuple(trip) for trip in trips]
            for p, trips in data["property_basis"].items()
        }
        return data

    @torch.no_grad()
    def re_encode_text_bank(self, text_bank: Sequence[str]) -> torch.Tensor:
        """Encode an arbitrary text bank with the current text encoder.
        Used downstream by extract_features when loading a fit result from JSON."""
        chunk = 512
        all_embs = []
        for i in range(0, len(text_bank), chunk):
            tok = self.tokenizer(list(text_bank[i : i + chunk])).to(self.device)
            embs = self.model.encode_text(tok)
            all_embs.append(F.normalize(embs, dim=-1))
        return torch.cat(all_embs, dim=0)


def project_c_ilh_to_properties(
    c_ilh_per_layer: Dict[str, torch.Tensor],
    property_basis: Dict[str, List[Tuple[int, int, int]]],
    text_embeddings: torch.Tensor,
    property_names: Sequence[str],
) -> Dict[str, torch.Tensor]:
    """Project per-image c_{i,l,h} onto property text bases.

    For each property p:
        property_maps[p][b, i, :] = sum_{(l, h, t) in basis[p]}
                                       <c_{i,l,h}[b], text[t]> * text[t]

    Args:
        c_ilh_per_layer: {"layer_{l}": (B, H, S=257, d')} from
            CLSContributionExtractor.extract_c_ilh()
        property_basis: {prop: [(layer, head, text_idx), ...]}
            from PaperTextSpan.fit()
        text_embeddings: (N_texts, d') L2-normalized
        property_names: order of properties in the output dict

    Returns:
        {prop: (B, S=257, d')} — index 0 is CLS source.
    """
    sample_key = next(iter(c_ilh_per_layer))
    B, _, S, d_shared = c_ilh_per_layer[sample_key].shape
    device = c_ilh_per_layer[sample_key].device
    dtype = c_ilh_per_layer[sample_key].dtype
    text_embeddings = text_embeddings.to(device=device, dtype=dtype)

    out = {
        p: torch.zeros(B, S, d_shared, device=device, dtype=dtype)
        for p in property_names
    }

    # Group basis by (layer, head) so we project a head's c_{i,l,h} onto its
    # selected directions in one matmul rather than per-text.
    for prop in property_names:
        triples = property_basis.get(prop, [])
        if not triples:
            continue
        by_lh: Dict[Tuple[int, int], List[int]] = {}
        for li, h, t_idx in triples:
            by_lh.setdefault((li, h), []).append(t_idx)
        for (li, h), idxs in by_lh.items():
            layer_key = f"layer_{li}"
            if layer_key not in c_ilh_per_layer:
                continue
            c_lh = c_ilh_per_layer[layer_key][:, h]              # (B, S, d')
            T_sub = text_embeddings[idxs]                        # (M, d')
            coefs = c_lh @ T_sub.T                               # (B, S, M)
            out[prop] = out[prop] + coefs @ T_sub                # (B, S, d')

    return out
