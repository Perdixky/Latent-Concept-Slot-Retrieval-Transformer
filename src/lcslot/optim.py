"""Optimizer factory for research training."""

from __future__ import annotations

from collections.abc import Iterable

import pytorch_optimizer as pto
import torch
from torch import nn

from lcslot.config import OptimizerConfig


SUPPORTED_OPTIMIZERS = ("adamw", "lion", "radam", "adabelief")


def build_optimizer(parameters: Iterable[nn.Parameter], config: OptimizerConfig) -> torch.optim.Optimizer:
    name = config.name.lower()
    if name == "adamw":
        return torch.optim.AdamW(
            parameters,
            lr=config.lr,
            weight_decay=config.weight_decay,
            betas=config.betas,
            eps=config.eps,
        )
    if name == "lion":
        return pto.Lion(parameters, lr=config.lr, weight_decay=config.weight_decay, betas=config.betas)
    if name == "radam":
        return pto.RAdam(parameters, lr=config.lr, weight_decay=config.weight_decay, betas=config.betas, eps=config.eps)
    if name == "adabelief":
        return pto.AdaBelief(parameters, lr=config.lr, weight_decay=config.weight_decay, betas=config.betas, eps=config.eps)
    supported = ", ".join(SUPPORTED_OPTIMIZERS)
    raise ValueError(f"Unsupported optimizer '{config.name}'. Supported optimizers: {supported}")
