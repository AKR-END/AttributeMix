"""Lightweight logging helpers used by the trainer + eval scripts."""

import sys
from typing import Any


def log_main(accelerator, *args: Any, **kwargs: Any) -> None:
    """Print only on the main process; always flush."""
    if accelerator.is_main_process:
        print(*args, **{**kwargs, "flush": True}, file=kwargs.get("file", sys.stdout))


def fmt_step_line(step: int, max_steps: int, loss: float, lr: float,
                  loss_low_t: float, loss_mid_t: float, loss_high_t: float) -> str:
    return (
        f"step {step:>6d}/{max_steps} | "
        f"loss {loss:.4f} | "
        f"t<333 {loss_low_t:.3f} t<667 {loss_mid_t:.3f} t>=667 {loss_high_t:.3f} | "
        f"lr {lr:.2e}"
    )
