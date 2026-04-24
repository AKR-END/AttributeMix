# M2 — training + qualitative evaluation runbook

End-to-end playbook for running M2 training on slurm and producing a grid of
per-property conditioning results every 2,500 steps.

---

## 0. One-time setup (per gnode)

On any fresh gnode `/ssd_scratch/<user>` is empty, so do this once:

```bash
# 1. redirect caches / checkpoints / wandb / conda envs to ssd_scratch
source /home2/eshaan.sharma/HD-CLIP-Gen/scripts/setup_env.sh

# 2. conda env (only if /ssd_scratch/eshaansharma/conda_envs/hdclip is empty)
conda create -p /ssd_scratch/eshaansharma/conda_envs/hdclip python=3.11 -y
conda activate /ssd_scratch/eshaansharma/conda_envs/hdclip
pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cu118

# 3. features — copy from wherever M1 has them
mkdir -p /ssd_scratch/akr/features
rsync -aP <source_host>:/ssd_scratch/akr/features/ /ssd_scratch/akr/features/

# 4. captions (one-shot; reads .txt side-files from the LAION tars)
/ssd_scratch/eshaansharma/conda_envs/hdclip/bin/python \
    scripts/build_caption_index.py
```

Expected state after setup:

```
/ssd_scratch/akr/features/
    shard_00_00000.pt          # M1 feature shards
    ...
    shard_counts.json          # written on first dataset init
    captions.json              # {laion_key: caption}
/ssd_scratch/eshaansharma/
    conda_envs/hdclip/         # python + torch
    checkpoints/m2/            # populated by training
    eval/                      # populated by qual evals
    logs/                      # slurm stdout/stderr
    wandb/                     # wandb run data
```

---

## 1. Submit the training job

Request 36 CPUs + 4 GPUs on gnode087 via [scripts/train_m2.sh](../scripts/train_m2.sh):

```bash
mkdir -p /ssd_scratch/eshaansharma/logs
sbatch /home2/eshaan.sharma/HD-CLIP-Gen/scripts/train_m2.sh
```

The script already pins `--nodelist=gnode087`, `--gres=gpu:4`, `-n 36`. If
gnode087 is unavailable, drop the `--nodelist` line and let slurm schedule.

### Monitoring

```bash
squeue -u eshaan.sharma                                           # queue state
scontrol show job <JOBID>                                         # details
tail -f /ssd_scratch/eshaansharma/logs/m2_train_<JOBID>.out       # live stdout
scancel <JOBID>                                                   # kill it
```

wandb run name prints near the top of the log. Open the wandb URL and smooth
`train/loss` / `train/loss_low_t` heavily (0.95-0.99); those are the curves
to trust, not per-step values.

### Expected timing (4× 2080 Ti)

| Step | Wall time | Notes |
|---|---|---|
| 0 — 1     | ~2-3 min  | cuDNN benchmarking on first microbatch |
| 1 — 2,500 | ~1.5-3 h  | first checkpoint + first qual eval grid |
| Full 50K  | ~36-48 h  | no `--time` cap — runs until it finishes or you cancel |

---

## 2. Qualitative evaluation every 2,500 steps

Training writes `/ssd_scratch/eshaansharma/checkpoints/m2/checkpoint-<N>/adapter.pt`
at every multiple of 2,500 steps. The eval sweep renders a 7-panel comparison
grid per checkpoint:

```
vanilla | none | shape | color | texture | scene | all
```

All seven panels share the same caption + seed + VAE latent noise, so the only
thing that changes across panels is what conditioning the UNet sees.

- `vanilla` — **stock SD v1.5**, no HDAttnProcessor installed at all. The
  adapter is *never touched* for this panel; the UNet's cross-attn runs
  with its original processors and text-only conditioning. This is the
  "what does the base model do?" reference.
- `none` — adapter installed, property inputs zeroed. Measures what the
  trained adapter does at uncond (matches training's CFG-dropout signal).
- `<prop>` — only that property's feature map active.
- `all` — every property active.

`vanilla` vs `none` tells you how much the trained adapter pulls on the
output **even when it's given no property signal**. Early in training that
gap should be small; it may grow as the adapter specializes.

### Getting a GPU for eval (while training is running)

Training holds all 4 GPUs on gnode087 until it finishes. Eval therefore runs
on a **separate interactive session**, not a batch job — that's why there's
no `.sbatch` for eval. Two options:

**Option A — interactive session on a different gnode (recommended).**
Grab one free GPU on another gnode with `srun`; the session lives in your
terminal so you can iterate on captions and indices quickly:

```bash
# from a login shell anywhere on ada
srun -A eshaan.sharma -n 4 --gres=gpu:1 --mem=24G \
     --time=01:00:00 --pty bash

# once inside the interactive shell:
cd /home2/eshaan.sharma/HD-CLIP-Gen
source scripts/setup_env.sh
nvidia-smi -L    # confirm 1 GPU is visible
```

If `srun` gives you a node that doesn't have `/ssd_scratch/akr/features`
populated, you'll need to rsync it once (see §0 step 3). Features for eval
are small enough that copying just one shard works too:

```bash
mkdir -p /ssd_scratch/akr/features
rsync -aP gnode087:/ssd_scratch/akr/features/shard_00_00000.pt \
    /ssd_scratch/akr/features/
```

**Option B — wait for training to finish, then run on gnode087.**
Training frees the GPUs when the job ends (~36-48h) or when you `scancel`
it. Then just `ssh gnode087` and run the commands below.

### Running the eval sweep

Once you're on a node with ≥1 free GPU and features are present, pick a
LAION sample and its caption, and sweep every existing checkpoint:

```bash
cd /home2/eshaan.sharma/HD-CLIP-Gen

bash scripts/eval_sweep.sh \
    /ssd_scratch/akr/features/shard_00_00000.pt \
    3 \
    "a close-up of a textured red ceramic bowl on a wooden table"
```

Positional args: `<shard_path> <row_idx> <caption>`.
- `shard_path` — any `shard_*.pt` under `/ssd_scratch/akr/features/`.
- `row_idx` — which row inside that shard (0-indexed; each shard has ~N
  rows as recorded in `shard_counts.json`).
- `caption` — a text prompt. Fresh runs use arbitrary captions; if you want
  to compare against the actual LAION caption for that row, see
  [scripts/build_caption_index.py](../scripts/build_caption_index.py) and
  look up the key in `/ssd_scratch/akr/features/captions.json`.

The sweep loops over every `checkpoint-N` with `N % 2500 == 0` that has
`adapter.pt` present, and renders a grid for each. It is **idempotent** —
if `eval/checkpoint-N/grid.png` already exists, that checkpoint is skipped.
So re-running the sweep after training produces another checkpoint just
catches up.

Wall time: ~2-3 min per checkpoint on a 2080 Ti (7 panels × 30 DDIM steps
+ VAE decode + first-call cuDNN warmup).

### Running a single checkpoint manually

Useful when you want to try different captions / shards / indices against
one specific checkpoint without redoing the whole sweep:

```bash
/ssd_scratch/eshaansharma/conda_envs/hdclip/bin/python scripts/eval_checkpoint.py \
    --checkpoint /ssd_scratch/eshaansharma/checkpoints/m2/checkpoint-2500/adapter.pt \
    --shard /ssd_scratch/akr/features/shard_00_00000.pt \
    --idx 3 \
    --caption "a close-up of a textured red ceramic bowl on a wooden table" \
    --out_dir /ssd_scratch/eshaansharma/eval/checkpoint-2500 \
    --symlink /ssd_scratch/eshaansharma/eval/latest_grid.png
```

Useful flags (all optional):
- `--seed 0` — latent-noise seed; same seed across runs means fluctuations
  are due to the checkpoint, not noise.
- `--steps 30` — DDIM steps. Bump to 50 for slightly cleaner images, or
  drop to 20 if iterating quickly.
- `--guidance 7.5` — classifier-free guidance weight on both text and
  properties.
- `--scale 1.0` — adapter strength; useful for ablating the adapter by
  passing `--scale 0.0` (effectively equivalent to `vanilla` panel but
  still going through HDAttnProcessor).

### Looking up a real LAION caption for a given row

If you want to match the caption the model was trained to associate with
that specific image:

```bash
/ssd_scratch/eshaansharma/conda_envs/hdclip/bin/python <<'PY'
import torch, json
shard = torch.load("/ssd_scratch/akr/features/shard_00_00000.pt",
                   map_location="cpu", weights_only=False, mmap=True)
idx = 3
key = shard["keys"][idx]
captions = json.load(open("/ssd_scratch/akr/features/captions.json"))
print("key:    ", key)
print("caption:", captions.get(key, "<missing>"))
PY
```

Then pass that caption string into the sweep / manual command above.

### Where the outputs land

```
/ssd_scratch/eshaansharma/eval/
    checkpoint-2500/
        grid.png                 # 7-panel horizontal strip, ~3 600 × 670 px
        individual/
            vanilla.png          # stock SD v1.5 (no adapter at all)
            none.png             # adapter installed, all prop tokens zeroed
            shape.png            # only shape active
            color.png
            texture.png
            scene.png
            all.png              # everything active
    checkpoint-5000/
        ...
    latest_grid.png              # symlink -> latest checkpoint's grid.png
```

### Viewing the grids

The symlink `latest_grid.png` always points at the most recent checkpoint's
grid, so you never have to remember step numbers.

From your laptop (easiest):

```bash
# one-off copy
scp gnode087:/ssd_scratch/eshaansharma/eval/latest_grid.png .
open latest_grid.png                              # macOS
xdg-open latest_grid.png                          # linux

# or copy every grid, for a flipbook of progress
scp -r gnode087:/ssd_scratch/eshaansharma/eval ~/m2_eval/
```

On the gnode directly (only if you have X forwarding):

```bash
xdg-open /ssd_scratch/eshaansharma/eval/latest_grid.png
```

VSCode Remote-SSH: open
`/ssd_scratch/eshaansharma/eval/latest_grid.png` in the file tree — the
editor renders PNGs inline.

### Running a single checkpoint manually

```bash
/ssd_scratch/eshaansharma/conda_envs/hdclip/bin/python scripts/eval_checkpoint.py \
    --checkpoint /ssd_scratch/eshaansharma/checkpoints/m2/checkpoint-2500/adapter.pt \
    --shard /ssd_scratch/akr/features/shard_00_00000.pt \
    --idx 3 \
    --caption "a close-up of a textured red ceramic bowl on a wooden table" \
    --out_dir /ssd_scratch/eshaansharma/eval/checkpoint-2500 \
    --symlink /ssd_scratch/eshaansharma/eval/latest_grid.png
```

### Reading the grid

- `vanilla` — true SD v1.5 baseline. No adapter in the picture.
- `none` — adapter present but zero input. Small gap vs. `vanilla`
  means the adapter mostly respects the base distribution; large gap
  means the adapter has warped the base model's uncond behavior.
- `shape` / `color` / `texture` / `scene` — one property active. Should
  deviate from `none` in a direction that reflects that property
  (shape → silhouette/geometry matches the real image; color → palette
  matches; texture → surface detail; scene → background/context).
- `all` — every property active. Should look closest to the real LAION
  image at that key.

Good signals of training progress:
- At checkpoint-2500, `all` already shows structure; `vanilla` and `none`
  look generic / caption-driven.
- Early on, individual single-property panels will look similar to `none`
  (adapter hasn't specialized yet). By ~10k steps they should visibly
  diverge from each other.
- `vanilla` should stay roughly constant across checkpoints — the base
  model isn't being trained. If it changes, something's wrong with the
  processor-swap logic in [eval_checkpoint.py](../scripts/eval_checkpoint.py).

---

## 3. Gotchas

- If you see per-step loss with `nan` in one of the timestep buckets, it
  just means zero samples from that batch fell into the bucket. Aggregate
  loss is the ground-truth signal; bucket NaNs are cosmetic.
- `accelerator.gather()` is a collective — every rank must call it.
  Don't reintroduce a `if accelerator.is_main_process:` guard around it
  (deadlocks NCCL; we've been burned by this once already).
- Use the env's own `accelerate` binary explicitly:
  `/ssd_scratch/eshaansharma/conda_envs/hdclip/bin/accelerate`. A stale
  `~/.local/bin/accelerate` from a different Python will crash before
  printing any error.
- `find_unused_parameters=True` adds ~5-10% overhead. Leave it on until
  training is stable; flip to `False` in
  [scripts/train_m2.py](../scripts/train_m2.py) later if you want the
  speedup. A prior NCCL-hang came from toggling it, so don't change it
  mid-run.
