"""
Paper-faithful CLIP-ViT feature extraction (Gandelsman et al. 2024).

This module implements the source-token decomposition c_{i,l,h} from
Eq. 5–6 of the paper, runs TextSpan on c_head^{l,h} with the paper's
3497-prompt general text bank, and produces per-property spatial shards
keyed on the paper's Table 2 head assignments.

Layout:
    extractor.py         CLSContributionExtractor — c_{i,l,h} (B, H, 257, 768)
    textspan.py          PaperTextSpan — greedy basis on c_head^{l,h}
    extract_features.py  Pipeline producing (N, 257, 768) shards per property
"""

from .extractor import CLSContributionExtractor, ExtractionConfig
from .textspan import PaperTextSpan, TextSpanConfig

__all__ = [
    "CLSContributionExtractor",
    "ExtractionConfig",
    "PaperTextSpan",
    "TextSpanConfig",
]
