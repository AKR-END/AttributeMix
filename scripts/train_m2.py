"""
Train the HD-CLIP-Gen M2 adapter stack on top of a frozen SD v1.5.

Multi-GPU via accelerate. Launch with:

    accelerate launch --num_processes 4 --mixed_precision fp16 \
        scripts/train_m2.py --config configs/train_m2.yaml

Trainable parameters:
  - PropertyResamplerBank (K=4 Perceiver-Resamplers, ~8 M total)
  - K=4 × to_k_ip / to_v_ip Linear layers per cross-attn site (~30-40 M)

Frozen:
  - UNet (all original weights), VAE, text encoder.

NOTE: Until M1 shards gain aligned VAE latents + captions, this script runs
on dummy random latents and empty captions — the loop is valid, but it does
not learn image reconstruction from real data. Swap the latent/caption
provider in src/m2/dataset.py when real data arrives.
"""

import argparse
import math
import os
import random
import sys
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from accelerate import Accelerator
from accelerate.utils import ProjectConfiguration, set_seed
from diffusers import AutoencoderKL, DDPMScheduler, UNet2DConditionModel
from torch.utils.data import DataLoader
from transformers import CLIPTextModel, CLIPTokenizer

from src.m2.dataset import (
    DummyLatentCaptionProvider,
    DummyShardDataset,
    PropertyShardDataset,
    cfg_dropout_,
    collate_fn,
)
from src.m2.hd_ip_adapter import HDIPAdapter, install_hd_adapter
from src.m2.resampler import PropertyResamplerBank


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--config", type=str, required=True)
    return p.parse_args()


def load_config(path: str):
    with open(path) as f:
        return yaml.safe_load(f)


def build_dataset(cfg, property_names):
    d = cfg["data"]
    provider = DummyLatentCaptionProvider(
        latent_shape=(4, cfg["training"]["resolution"] // 8, cfg["training"]["resolution"] // 8),
        seed=cfg["dummy_provider"].get("seed", 0),
    )
    if d.get("dummy_shards", False):
        return DummyShardDataset(
            length=d.get("dummy_len", 64),
            property_names=property_names,
            latent_caption_provider=provider,
        )
    return PropertyShardDataset(
        features_dir=d["features_dir"],
        property_names=property_names,
        latent_caption_provider=provider,
        max_shards=d.get("max_shards"),
        cache_size=d.get("cache_size", 2),
        shard_pattern=d.get("shard_pattern", "shard_*.pt"),
    )


def main():
    args = parse_args()
    cfg = load_config(args.config)

    output_dir = Path(cfg["paths"]["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)

    accelerator = Accelerator(
        mixed_precision=cfg["training"]["mixed_precision"],
        gradient_accumulation_steps=cfg["training"]["grad_accum_steps"],
        log_with=cfg["logging"]["report_to"] if cfg["logging"]["report_to"] != "none" else None,
        project_config=ProjectConfiguration(project_dir=str(output_dir), logging_dir=str(output_dir / "logs")),
    )
    if accelerator.is_main_process:
        print(f"Accelerator: {accelerator.num_processes} processes, mixed_precision={cfg['training']['mixed_precision']}")

    set_seed(cfg["training"]["seed"])

    property_names = cfg["adapter"]["property_names"]
    num_queries = cfg["adapter"]["num_queries"]
    num_tokens_per_prop = [num_queries] * len(property_names)

    # -----------------------------------------------------------------
    # Load frozen backbones
    # -----------------------------------------------------------------
    base = cfg["pretrained"]["base_model"]
    tokenizer = CLIPTokenizer.from_pretrained(base, subfolder="tokenizer")
    text_encoder = CLIPTextModel.from_pretrained(base, subfolder="text_encoder")
    vae = AutoencoderKL.from_pretrained(base, subfolder="vae")
    unet = UNet2DConditionModel.from_pretrained(base, subfolder="unet")
    noise_scheduler = DDPMScheduler.from_pretrained(base, subfolder="scheduler")

    weight_dtype = torch.float16 if cfg["training"]["mixed_precision"] == "fp16" else (
        torch.bfloat16 if cfg["training"]["mixed_precision"] == "bf16" else torch.float32
    )

    vae.requires_grad_(False)
    text_encoder.requires_grad_(False)
    unet.requires_grad_(False)
    vae.to(accelerator.device, dtype=weight_dtype)
    text_encoder.to(accelerator.device, dtype=weight_dtype)
    unet.to(accelerator.device, dtype=weight_dtype)

    if cfg["training"]["gradient_checkpointing"]:
        unet.enable_gradient_checkpointing()

    # -----------------------------------------------------------------
    # Build trainable bits
    # -----------------------------------------------------------------
    resampler_bank = PropertyResamplerBank(
        property_names=property_names,
        dim=unet.config.cross_attention_dim,
        depth=cfg["adapter"]["resampler_depth"],
        heads=cfg["adapter"]["resampler_heads"],
        num_queries=num_queries,
        ff_mult=cfg["adapter"]["resampler_ff_mult"],
    )

    adapter_modules = install_hd_adapter(
        unet,
        property_names=property_names,
        num_tokens_per_prop=num_tokens_per_prop,
        scale=cfg["adapter"]["scale"],
        warm_start=cfg["adapter"]["warm_start"],
    )

    adapter = HDIPAdapter(unet=unet, resampler_bank=resampler_bank, adapter_modules=adapter_modules)
    if accelerator.is_main_process:
        n_train = sum(p.numel() for p in adapter.trainable_parameters())
        print(f"Trainable params: {n_train/1e6:.2f} M")

    # -----------------------------------------------------------------
    # Dataset / loader
    # -----------------------------------------------------------------
    dataset = build_dataset(cfg, property_names)
    if accelerator.is_main_process:
        print(f"Dataset size: {len(dataset)}")

    loader = DataLoader(
        dataset,
        batch_size=cfg["training"]["batch_size_per_gpu"],
        shuffle=True,
        num_workers=cfg["training"]["num_workers"],
        collate_fn=collate_fn,
        drop_last=True,
        pin_memory=True,
    )

    # -----------------------------------------------------------------
    # Optimizer / scheduler
    # -----------------------------------------------------------------
    optimizer = torch.optim.AdamW(
        list(adapter.trainable_parameters()),
        lr=cfg["training"]["learning_rate"],
        betas=tuple(cfg["training"]["adam_betas"]),
        eps=cfg["training"]["adam_eps"],
        weight_decay=cfg["training"]["weight_decay"],
    )

    from diffusers.optimization import get_scheduler

    lr_scheduler = get_scheduler(
        cfg["training"]["lr_scheduler"],
        optimizer=optimizer,
        num_warmup_steps=cfg["training"]["lr_warmup_steps"],
        num_training_steps=cfg["training"]["max_train_steps"],
    )

    adapter, optimizer, loader, lr_scheduler = accelerator.prepare(
        adapter, optimizer, loader, lr_scheduler
    )

    if accelerator.is_main_process and cfg["logging"]["report_to"] not in (None, "none"):
        accelerator.init_trackers(
            cfg["logging"].get("wandb_project", "hd-clip-gen"),
            config=cfg,
            init_kwargs={"wandb": {"name": cfg["logging"].get("run_name")}}
            if cfg["logging"]["report_to"] == "wandb"
            else {},
        )

    # Optionally resume
    global_step = 0
    if cfg["paths"].get("resume_from"):
        accelerator.load_state(cfg["paths"]["resume_from"])
        # best-effort global_step recovery
        try:
            global_step = int(Path(cfg["paths"]["resume_from"]).name.split("-")[-1])
        except Exception:
            pass
        if accelerator.is_main_process:
            print(f"Resumed from {cfg['paths']['resume_from']} (global_step={global_step})")

    # -----------------------------------------------------------------
    # Training loop
    # -----------------------------------------------------------------
    rng = random.Random(cfg["training"]["seed"] + accelerator.process_index)
    max_steps = cfg["training"]["max_train_steps"]
    log_every = cfg["logging"]["log_every"]
    save_every = cfg["logging"]["save_every"]

    adapter.train()
    loader_iter = iter(loader)
    while global_step < max_steps:
        try:
            batch = next(loader_iter)
        except StopIteration:
            loader_iter = iter(loader)
            batch = next(loader_iter)

        with accelerator.accumulate(adapter):
            prop_feats = {p: v.to(accelerator.device) for p, v in batch["prop_feats"].items()}
            latents = batch["vae_latent"].to(accelerator.device, dtype=weight_dtype)
            captions = list(batch["caption"])

            # Classifier-free-guidance dropout on a fresh dict copy (avoid
            # clobbering the loader's tensors on next epoch)
            prop_feats = {k: v.clone() for k, v in prop_feats.items()}
            prop_feats, captions = cfg_dropout_(
                prop_feats,
                captions,
                p_drop_image=cfg["training"]["cfg_drop_image"],
                p_drop_text=cfg["training"]["cfg_drop_text"],
                generator=rng,
            )

            # Text encoding (frozen)
            tok = tokenizer(
                captions,
                padding="max_length",
                truncation=True,
                max_length=tokenizer.model_max_length,
                return_tensors="pt",
            ).to(accelerator.device)
            with torch.no_grad():
                text_embeds = text_encoder(tok.input_ids, attention_mask=tok.attention_mask)[0]
                text_embeds = text_embeds.to(dtype=weight_dtype)

            # Sample noise / timestep / form noisy latents
            noise = torch.randn_like(latents)
            bsz = latents.shape[0]
            timesteps = torch.randint(
                0, noise_scheduler.config.num_train_timesteps, (bsz,), device=latents.device
            ).long()
            noisy_latents = noise_scheduler.add_noise(latents, noise, timesteps)

            # prop_feats to weight_dtype so the resampler stays in fp16/bf16
            prop_feats_cast = {k: v.to(dtype=weight_dtype) for k, v in prop_feats.items()}
            noise_pred = adapter(noisy_latents, timesteps, text_embeds, prop_feats_cast)

            # Target depends on scheduler prediction type
            if noise_scheduler.config.prediction_type == "epsilon":
                target = noise
            elif noise_scheduler.config.prediction_type == "v_prediction":
                target = noise_scheduler.get_velocity(latents, noise, timesteps)
            else:
                raise ValueError(f"Unknown prediction type {noise_scheduler.config.prediction_type}")

            loss = F.mse_loss(noise_pred.float(), target.float(), reduction="mean")

            accelerator.backward(loss)
            if accelerator.sync_gradients:
                accelerator.clip_grad_norm_(
                    list(adapter.trainable_parameters()), cfg["training"]["max_grad_norm"]
                )
            optimizer.step()
            lr_scheduler.step()
            optimizer.zero_grad(set_to_none=True)

        if accelerator.sync_gradients:
            global_step += 1

            if accelerator.is_main_process and global_step % log_every == 0:
                loss_val = accelerator.gather(loss.detach()).mean().item()
                print(
                    f"step {global_step:>6d}/{max_steps} | "
                    f"loss {loss_val:.4f} | lr {lr_scheduler.get_last_lr()[0]:.2e}"
                )
                if cfg["logging"]["report_to"] not in (None, "none"):
                    accelerator.log(
                        {"train/loss": loss_val, "train/lr": lr_scheduler.get_last_lr()[0]},
                        step=global_step,
                    )

            if global_step % save_every == 0 or global_step == max_steps:
                save_dir = output_dir / f"checkpoint-{global_step}"
                if accelerator.is_main_process:
                    save_dir.mkdir(parents=True, exist_ok=True)
                    unwrapped = accelerator.unwrap_model(adapter)
                    torch.save(unwrapped.state_dict_for_save(), save_dir / "adapter.pt")
                    print(f"  -> saved adapter to {save_dir}")
                accelerator.save_state(str(save_dir))

    accelerator.end_training()


if __name__ == "__main__":
    main()
