# M2 Training Guide

Everything you need to train the HD-CLIP-Gen M2 adapter stack on the
IIIT cluster (3-4× NVIDIA RTX 2080 Ti, 11 GB each).

---

## 1. One-time environment setup

1. Redirect caches and envs to `/ssd_scratch/eshaansharma/`:

   ```bash
   source scripts/setup_env.sh
   ```

   Consider adding that `source` line to `~/.bashrc` so every login reuses the
   same paths. Do **not** store conda envs under `$HOME` — they will blow your
   quota.

2. Create a conda env on the SSD:

   ```bash
   conda create -p /ssd_scratch/eshaansharma/conda_envs/hdclip python=3.10 -y
   conda activate /ssd_scratch/eshaansharma/conda_envs/hdclip
   pip install -r requirements.txt
   ```

3. Log into wandb (optional):

   ```bash
   wandb login
   ```

4. Accept the SD v1.5 license on HuggingFace once, so the first download
   under `HF_HOME` works.

---

## 2. Trainable footprint

Frozen: UNet, VAE, text encoder.
Trained:
- `PropertyResamplerBank` — 4 × Resampler(depth=4, heads=8, Q=8, dim=768)
  ≈ **~8 M params total**
- `HDAttnProcessor.to_k_ip / to_v_ip` — 4 properties × 2 Linear per cross-attn
  layer × 16 cross-attn layers ≈ **~30-40 M params**

Total trainable: **~35-50 M params**. Adam state in fp32 ≈ 400-600 MB.

Frozen UNet in fp16 ≈ 1.7 GB, VAE fp16 ≈ 0.3 GB, text encoder fp16 ≈ 0.25 GB.
Static VRAM per GPU is ~3 GB before activations.

---

## 3. Memory budget on 11 GB 2080 Ti

| Component | VRAM (fp16) |
|---|---|
| UNet weights | 1.7 GB |
| VAE weights | 0.3 GB |
| Text encoder weights | 0.25 GB |
| Adapter (resampler + K/V) fp32 master + fp16 copy + Adam | ~1.2 GB |
| Activations @ batch 2, 512², grad-ckpt on | ~6 GB |
| Everything else | ~0.5 GB |
| **Total** | **~10 GB** |

Gradient checkpointing on the UNet is **mandatory** at 512 × 512. Dropping to
384 × 384 gives ~1.5 GB headroom if memory is tight.

---

## 4. Launch commands

Single GPU (sanity check):

```bash
source scripts/setup_env.sh
accelerate launch --num_processes 1 --mixed_precision fp16 \
    scripts/train_m2.py --config configs/train_m2.yaml
```

Four GPUs on one node:

```bash
source scripts/setup_env.sh
accelerate launch \
    --num_processes 4 \
    --mixed_precision fp16 \
    --multi_gpu \
    scripts/train_m2.py --config configs/train_m2.yaml
```

With `batch_size_per_gpu=2`, `grad_accum_steps=8`, and 4 GPUs →
**effective batch = 64**. 50K steps ≈ 3.2 M samples seen, which matches the
proposal's ~2-3 days budget.

Three GPUs: same command with `--num_processes 3`; raise `grad_accum_steps`
to 11 to keep effective batch ~64.

---

## 5. How DDP is used

`accelerate` wraps `HDIPAdapter` in `DistributedDataParallel`. Only the
trainable submodules (`resampler_bank`, `adapter_modules`) participate in the
allreduce — the frozen UNet has `requires_grad=False` so DDP skips its
parameters. Gradient accumulation is handled by `accelerator.accumulate(...)`:
it defers the optimizer step until `grad_accum_steps` microbatches are
accumulated, so allreduce only fires once per effective batch.

The dataset is automatically sharded per rank by `accelerator.prepare(loader)`
— no manual sampler needed.

---

## 6. Dummy data caveat

Until M1 ships aligned VAE latents + captions, the loop runs on
**random** latents and empty captions (`src/m2/dataset.py:DummyLatentCaptionProvider`).
The loss will go down — the model learns to denoise Gaussian noise
conditioned on the (real) property features — but it will not learn to
reconstruct real images. This is good enough for:

- shape-checking the pipeline end-to-end
- measuring per-GPU throughput
- profiling memory

To swap in real latents later, implement a `LatentCaptionProvider` that
reads from an aligned latent-shard directory (same indexing scheme as the
feature shards) and plug it into `build_dataset()` in `scripts/train_m2.py`.

---

## 7. Checkpoints

Saved every `save_every` steps under `${paths.output_dir}/checkpoint-<step>/`.
Two artifacts per checkpoint:

- `adapter.pt` — just the trainable state (small; use this for inference)
- `accelerator` state subdir — full optimizer + RNG state for resume

Resume:

```yaml
# configs/train_m2.yaml
paths:
  resume_from: /ssd_scratch/eshaansharma/checkpoints/m2/checkpoint-25000
```

---

## 8. Inference with property mixing

```bash
python scripts/infer_m2.py \
    --config configs/train_m2.yaml \
    --ckpt /ssd_scratch/eshaansharma/checkpoints/m2/checkpoint-50000/adapter.pt \
    --prompt "" \
    --shape-source  /path/shard_00_00000.pt:42 \
    --color-source  /path/shard_00_00000.pt:17 \
    --texture-source /path/shard_00_00000.pt:17 \
    --scene-source  /path/shard_00_00000.pt:42 \
    --prop-scale shape=1.0 color=0.8 texture=0.6 scene=1.0 \
    --out out.png
```

Omit any `--<prop>-source` to zero that stream (remove that property).
Use `--prop-scale` to dial each property independently — this is the main
knob for the proposal's disentanglement analysis.
