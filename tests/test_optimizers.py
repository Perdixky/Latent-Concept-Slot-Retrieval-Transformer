import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pytest
import torch

from lcslot.config import OptimizerConfig, SchedulerConfig
from lcslot.optim import build_optimizer
from lcslot.schedulers import build_scheduler


def test_build_optimizer_supports_adamw_and_lion():
    parameter = torch.nn.Parameter(torch.tensor([1.0]))

    adamw = build_optimizer([parameter], OptimizerConfig(name="adamw", lr=1e-3, weight_decay=0.01))
    lion = build_optimizer([parameter], OptimizerConfig(name="lion", lr=1e-4, weight_decay=0.0))

    assert adamw.__class__.__name__ == "AdamW"
    assert lion.__class__.__name__ == "Lion"


def test_build_optimizer_rejects_unknown_name():
    parameter = torch.nn.Parameter(torch.tensor([1.0]))

    with pytest.raises(ValueError, match="Unsupported optimizer"):
        build_optimizer([parameter], OptimizerConfig(name="unknown"))


def test_warmup_cosine_scheduler_increases_then_decays_lr():
    parameter = torch.nn.Parameter(torch.tensor([1.0]))
    optimizer = torch.optim.AdamW([parameter], lr=1.0)
    scheduler = build_scheduler(
        optimizer,
        SchedulerConfig(name="warmup_cosine", warmup_steps=2, total_steps=6, min_lr_ratio=0.1),
    )

    lrs = []
    for _ in range(6):
        optimizer.step()
        scheduler.step()
        lrs.append(optimizer.param_groups[0]["lr"])

    assert lrs[0] < lrs[1]
    assert lrs[-1] < lrs[1]
    assert lrs[-1] >= 0.1
