# AttributeMix · Disentangled Visual Conditioning for Image Generation

Can a generated image borrow its shape from one reference and its color from another? This project separates **shape, color, texture and scene** into four conditioning streams for Stable Diffusion 1.5.

## From a reference image to a generation

| Stage | Implementation | Output |
| --- | --- | --- |
| Extract | [CLIP features and TextSpan projections](feature_extract/) | One 256 × 768 feature map per property and image |
| Compress | [Adapter modules](src/m2/) | A short sequence of tokens for each stream |
| Condition | [Decoupled cross-attention](src/m2/hd_attn_processor.py) | Property-specific contributions during denoising |
| Compare | [Validation script](scripts/eval_valset.py) | Seven panels per example with shared initial noise |

## Mix two references

Use Python 3.11 and install the dependencies in a fresh GPU environment. Review the [training guide](docs/M2_TRAINING.md) and [feature format](docs/M2_INPUT.md) first. The example assumes a trained adapter and a compatible feature shard with at least 43 images. Replace the two example paths with local files.

```bash
python -m pip install -r requirements.txt
python scripts/infer_m2.py --config configs/train_m2.yaml   --ckpt checkpoints/adapter.pt --prompt "a photo of a cat"   --shape-source features/shard.pt:42 --color-source features/shard.pt:17   --seed 42 --out mixed.png
```

Omitted streams are zeroed. Hold the prompt, seed and shape row fixed, then change only the color row. Inspect whether the silhouette and background also change. Independent control is the hypothesis under test.

[Project proposal](docs/proposal.pdf) · [Cluster setup](docs/M2_RUN.md) · [Training entry point](scripts/train_m2.py) · [Evaluation metrics](evaluation/metrics.py)
