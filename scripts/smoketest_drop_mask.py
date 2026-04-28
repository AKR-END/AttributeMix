"""
Smoke test for the mask-based CFG dropout.

Verifies that with `drop_mask`:
  1. Forward output for dropped samples' property tokens is exactly zero.
  2. Backward gradient through that property's resampler params, summed
     over dropped samples, is exactly zero (because their output got
     multiplied by 0 → grad through that path is 0).
  3. cfg_dropout_ produces masks of correct shape/dtype with sane row
     counts under both subset and legacy schedules.

CPU-only. Run from repo root:

    python scripts/smoketest_drop_mask.py
"""

import random
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.m2.dataset import cfg_dropout_
from src.m2.resampler import PropertyResamplerBank


def main():
    torch.manual_seed(0)
    rng = random.Random(0)

    property_names = ("shape", "color", "texture", "scene")
    K = len(property_names)
    B, N, D = 4, 16, 32   # tiny dims, CPU-friendly
    Q = 4

    bank = PropertyResamplerBank(
        property_names=property_names,
        dim=D,
        depth=2,
        heads=4,
        num_queries=Q,
        ff_mult=2,
    )
    prop_feats = {p: torch.randn(B, N, D, requires_grad=False) for p in property_names}

    # ---- 1) sanity on cfg_dropout_ (subset schedule) ---------------------
    captions = [""] * B
    schedule = {"all_on": 0, "single": 0, "double": 1, "triple": 0, "all_off": 0}
    drop_mask, _ = cfg_dropout_(
        captions=captions,
        property_names=property_names,
        batch_size=B,
        p_drop_image=0.0,
        p_drop_text=0.0,
        rng=rng,
        subset_schedule=schedule,
    )
    # "double" mode: keep 2, drop 2 → exactly 2 True per sample across props
    drop_count = torch.stack(
        [drop_mask[p] for p in property_names], dim=0
    ).sum(dim=0)   # (B,)
    assert torch.all(drop_count == 2), f"expected 2 drops per sample, got {drop_count}"
    print("[ok] subset 'double' mode: 2 drops per sample.")

    # ---- 2) forward output zero for dropped samples ----------------------
    out = bank(prop_feats, drop_mask=drop_mask)
    # out: (B, K*Q, D). Token slice for property p covers cols [iQ : (i+1)Q].
    for i, p in enumerate(property_names):
        slice_p = out[:, i * Q:(i + 1) * Q, :]   # (B, Q, D)
        for b in range(B):
            if drop_mask[p][b]:
                max_abs = slice_p[b].abs().max().item()
                assert max_abs == 0.0, (
                    f"property {p} sample {b} dropped but has nonzero output "
                    f"(max abs {max_abs})"
                )
            else:
                # kept samples should not be all zero (resampler produces signal)
                max_abs = slice_p[b].abs().max().item()
                assert max_abs > 0.0, (
                    f"property {p} sample {b} kept but output is zero"
                )
    print("[ok] forward: dropped tokens are zero, kept tokens are nonzero.")

    # ---- 3) backward: zero gradient for dropped property params ----------
    # Construct a loss that depends only on the bank output.
    # If the mask works, gradient w.r.t. a property's resampler params,
    # contributed by a dropped sample, is exactly zero.
    # Easiest test: set all_off for half the batch on one specific property,
    # then check that property's params still get gradient overall (from
    # the other half), but a per-sample-isolated grad check works too.
    # Here we run: drop ALL samples for property "shape" only.
    drop_mask2 = {p: torch.zeros(B, dtype=torch.bool) for p in property_names}
    drop_mask2["shape"][:] = True
    out2 = bank(prop_feats, drop_mask=drop_mask2)
    # Shape's slice should be exactly zero across ALL samples.
    shape_slice = out2[:, 0:Q, :]
    assert shape_slice.abs().max().item() == 0.0, (
        f"shape slice should be zero everywhere, max abs "
        f"{shape_slice.abs().max().item()}"
    )

    loss = out2.pow(2).mean()   # depends on color/texture/scene only
    bank.zero_grad(set_to_none=True)
    loss.backward()

    # All shape resampler params must have zero gradient
    shape_resampler = bank.resamplers["shape"]
    for n, param in shape_resampler.named_parameters():
        assert param.grad is None or param.grad.abs().max().item() == 0.0, (
            f"shape param {n} has nonzero grad ({param.grad.abs().max().item()}) "
            f"but all shape samples were dropped"
        )
    # And at least one OTHER property's resampler param must have NONZERO grad
    other_grad_exists = False
    for n, param in bank.resamplers["color"].named_parameters():
        if param.grad is not None and param.grad.abs().max().item() > 0.0:
            other_grad_exists = True
            break
    assert other_grad_exists, "color resampler params got no gradient (unexpected)"
    print("[ok] backward: dropped property has zero grad; kept property has grad.")

    # ---- 4) None-mask path: all samples get tokens -----------------------
    out3 = bank(prop_feats, drop_mask=None)
    assert out3.abs().max().item() > 0.0, "no-mask output unexpectedly zero"
    assert out3.shape == (B, K * Q, D), f"unexpected shape {out3.shape}"
    print("[ok] drop_mask=None reproduces unmasked output.")

    # ---- 5) legacy bernoulli mode produces masks of right shape/dtype ----
    captions = [""] * B
    drop_mask3, _ = cfg_dropout_(
        captions=captions,
        property_names=property_names,
        batch_size=B,
        p_drop_image=0.0,
        p_drop_text=0.0,
        rng=rng,
        p_drop_per_prop=0.5,
    )
    for p in property_names:
        assert drop_mask3[p].shape == (B,)
        assert drop_mask3[p].dtype == torch.bool
    print("[ok] legacy bernoulli mode: shapes/dtypes are correct.")

    print("\nAll smoke tests passed.")


if __name__ == "__main__":
    main()
