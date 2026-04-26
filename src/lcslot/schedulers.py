"""Learning-rate scheduler factory."""

from __future__ import annotations

import math

import torch

from lcslot.config import SchedulerConfig


SUPPORTED_SCHEDULERS = ("constant", "warmup_cosine", "one_cycle")


def build_scheduler(optimizer: torch.optim.Optimizer, config: SchedulerConfig):
    name = config.name.lower()
    if name == "constant":
        return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lambda _step: 1.0)
    if name == "warmup_cosine":
        return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=_warmup_cosine_lambda(config))
    if name == "one_cycle":
        max_lr = max(group["lr"] for group in optimizer.param_groups)
        return torch.optim.lr_scheduler.OneCycleLR(
            optimizer,
            max_lr=max_lr,
            total_steps=max(1, config.total_steps),
            pct_start=min(0.95, max(0.01, config.warmup_steps / max(1, config.total_steps))),
        )
    supported = ", ".join(SUPPORTED_SCHEDULERS)
    raise ValueError(f"Unsupported scheduler '{config.name}'. Supported schedulers: {supported}")


def _warmup_cosine_lambda(config: SchedulerConfig):
    warmup_steps = max(0, config.warmup_steps)
    total_steps = max(1, config.total_steps)
    min_ratio = config.min_lr_ratio

    def lr_lambda(step: int) -> float:
        if warmup_steps > 0 and step <= warmup_steps:
            return max(min_ratio, step / warmup_steps)
        progress_denominator = max(1, total_steps - warmup_steps)
        progress = min(1.0, max(0.0, (step - warmup_steps) / progress_denominator))
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return min_ratio + (1.0 - min_ratio) * cosine

    return lr_lambda
