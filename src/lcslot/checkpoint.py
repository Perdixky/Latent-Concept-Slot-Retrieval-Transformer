"""Checkpoint save/load helpers."""

from __future__ import annotations

import os
import tempfile
from dataclasses import dataclass, field
from typing import Any
from pathlib import Path

import torch
from torch import nn


@dataclass(frozen=True)
class CheckpointState:
    step: int
    best_metric: float | None = None
    metrics: dict[str, float] = field(default_factory=dict)
    config: dict[str, Any] = field(default_factory=dict)


def save_checkpoint(
    path: str | Path,
    *,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler,
    state: CheckpointState,
) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict() if scheduler is not None else None,
        "step": state.step,
        "best_metric": state.best_metric,
        "metrics": dict(state.metrics),
        "config": dict(state.config),
    }
    with tempfile.NamedTemporaryFile(dir=target.parent, delete=False, suffix=".tmp") as handle:
        tmp_path = Path(handle.name)
    try:
        torch.save(payload, tmp_path)
        os.replace(tmp_path, target)
    finally:
        if tmp_path.exists():
            tmp_path.unlink()


def load_checkpoint(
    path: str | Path,
    *,
    model: nn.Module,
    optimizer: torch.optim.Optimizer | None = None,
    scheduler=None,
    map_location: str | torch.device = "cpu",
) -> CheckpointState:
    source = Path(path)
    if not source.exists():
        raise FileNotFoundError(f"checkpoint does not exist: {source}")
    payload = torch.load(source, map_location=map_location, weights_only=False)
    model.load_state_dict(payload["model"])
    if optimizer is not None:
        try:
            optimizer.load_state_dict(payload["optimizer"])
        except Exception as exc:
            raise ValueError(
                "Optimizer state could not be loaded. This usually means the checkpoint "
                "was created with a different optimizer. Resume with the same optimizer "
                "or use a checkpoint that includes experiment config metadata."
            ) from exc
    if scheduler is not None and payload.get("scheduler") is not None:
        scheduler.load_state_dict(payload["scheduler"])
    return CheckpointState(
        step=int(payload["step"]),
        best_metric=payload.get("best_metric"),
        metrics=dict(payload.get("metrics", {})),
        config=dict(payload.get("config", {})),
    )


def load_checkpoint_config(path: str | Path, map_location: str | torch.device = "cpu") -> dict[str, Any]:
    source = Path(path)
    if not source.exists():
        raise FileNotFoundError(f"checkpoint does not exist: {source}")
    payload = torch.load(source, map_location=map_location, weights_only=False)
    return dict(payload.get("config", {}))
