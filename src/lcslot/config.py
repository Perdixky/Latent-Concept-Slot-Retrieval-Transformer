"""Configuration schema and loading helpers."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Sequence

from omegaconf import OmegaConf


@dataclass(frozen=True)
class ModelConfig:
    vocab_size: int = 512
    dim: int = 32
    slot_count: int = 4
    top_k: int = 2
    max_length: int = 32
    num_answer_classes: int = 4
    transformer_heads: int = 4
    transformer_layers: int = 1
    retention: float = 0.7
    answer_weight: float = 1.0
    contrastive_weight: float = 0.25
    budget_weight: float = 0.01
    diversity_weight: float = 0.01
    entropy_weight: float = 0.01
    distill_weight: float = 0.1


@dataclass(frozen=True)
class OptimizerConfig:
    name: str = "adamw"
    lr: float = 3e-3
    weight_decay: float = 0.01
    betas: tuple[float, float] = (0.9, 0.999)
    eps: float = 1e-8


@dataclass(frozen=True)
class SchedulerConfig:
    name: str = "warmup_cosine"
    warmup_steps: int = 2
    total_steps: int = 20
    min_lr_ratio: float = 0.1


@dataclass(frozen=True)
class TrainerConfig:
    steps: int = 20
    grad_accumulation_steps: int = 1
    max_grad_norm: float = 1.0
    amp: bool = True
    seed: int = 5
    log_every: int = 1
    checkpoint_every: int = 10


@dataclass(frozen=True)
class PathsConfig:
    output_dir: str = "runs/default"
    checkpoint_name: str = "checkpoint.pt"


@dataclass(frozen=True)
class ExperimentConfig:
    model: ModelConfig = field(default_factory=ModelConfig)
    optimizer: OptimizerConfig = field(default_factory=OptimizerConfig)
    scheduler: SchedulerConfig = field(default_factory=SchedulerConfig)
    trainer: TrainerConfig = field(default_factory=TrainerConfig)
    paths: PathsConfig = field(default_factory=PathsConfig)


def project_root() -> Path:
    return Path(__file__).resolve().parents[2]


def load_config(overrides: Sequence[str] | None = None, config_path: Path | None = None) -> ExperimentConfig:
    path = config_path or project_root() / "configs" / "train.yaml"
    raw = OmegaConf.load(path)
    raw = _resolve_defaults(raw, path.parent)
    if overrides:
        raw = OmegaConf.merge(raw, OmegaConf.from_dotlist(list(overrides)))
    data = OmegaConf.to_container(raw, resolve=True)
    if not isinstance(data, dict):
        raise TypeError("configuration root must be a mapping")
    return _from_mapping(data)


def load_config_from_mapping(data: dict, overrides: Sequence[str] | None = None) -> ExperimentConfig:
    raw = OmegaConf.create(data)
    if overrides:
        raw = OmegaConf.merge(raw, OmegaConf.from_dotlist(list(overrides)))
    resolved = OmegaConf.to_container(raw, resolve=True)
    if not isinstance(resolved, dict):
        raise TypeError("configuration root must be a mapping")
    return _from_mapping(resolved)


def _resolve_defaults(raw, base_dir: Path):
    merged = OmegaConf.create({})
    defaults = raw.get("defaults", [])
    for item in defaults:
        if not isinstance(item, dict):
            continue
        for group, name in item.items():
            if group == "_self_":
                continue
            child = OmegaConf.load(base_dir / group / f"{name}.yaml")
            merged = OmegaConf.merge(merged, {group: child})
    without_defaults = OmegaConf.create({key: value for key, value in raw.items() if key != "defaults"})
    return OmegaConf.merge(merged, without_defaults)


def _from_mapping(data: dict) -> ExperimentConfig:
    return ExperimentConfig(
        model=ModelConfig(**data.get("model", {})),
        optimizer=OptimizerConfig(**_tuple_betas(data.get("optimizer", {}))),
        scheduler=SchedulerConfig(**data.get("scheduler", {})),
        trainer=TrainerConfig(**data.get("trainer", {})),
        paths=PathsConfig(**data.get("paths", {})),
    )


def _tuple_betas(data: dict) -> dict:
    copied = dict(data)
    if "betas" in copied:
        copied["betas"] = tuple(copied["betas"])
    return copied
