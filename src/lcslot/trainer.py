"""Training utilities for the PyTorch LCSlot model."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch.optim import AdamW
from tqdm.auto import trange

from lcslot.torch_model import LCSlotConfig, LatentConceptSlotRetrievalModel


@dataclass(frozen=True)
class TrainingReport:
    steps: int
    initial_loss: float
    final_loss: float
    parameter_delta: float
    loss_terms: dict[str, float]


def train_toy_model(steps: int = 20, seed: int = 1, show_progress: bool = False) -> TrainingReport:
    if steps <= 0:
        raise ValueError("steps must be positive")

    torch.manual_seed(seed)
    model = LatentConceptSlotRetrievalModel(
        LCSlotConfig(
            vocab_size=512,
            dim=32,
            slot_count=4,
            top_k=2,
            num_answer_classes=4,
            transformer_heads=4,
            transformer_layers=1,
        )
    )
    optimizer = AdamW(model.parameters(), lr=3e-3)
    batch = model.build_training_example(
        history=[
            "memory bank stores exact concrete details",
            "concept slots update abstract reading state",
            "slot queries retrieve logical support chunks",
            "retrieval context groups by relevance and sorts by time",
            "duplicate chunks across retrieval groups are preserved",
        ],
        question="how should slot retrieval organize support chunks",
        target_label=2,
        target_support_index=2,
        teacher_logits=torch.tensor([[0.1, 0.2, 1.8, -0.3]]),
    )

    first_loss = None
    final_terms: dict[str, float] = {}
    before = torch.cat([parameter.detach().flatten().cpu() for parameter in model.parameters()])
    iterator = trange(steps, disable=not show_progress, desc="training")
    for _ in iterator:
        optimizer.zero_grad(set_to_none=True)
        losses = model.training_step(batch)
        losses.total.backward()
        optimizer.step()
        if first_loss is None:
            first_loss = float(losses.total.detach().cpu().item())
        final_terms = {
            "total": float(losses.total.detach().cpu().item()),
            "answer": float(losses.answer.detach().cpu().item()),
            "contrastive": float(losses.contrastive.detach().cpu().item()),
            "budget": float(losses.budget.detach().cpu().item()),
            "diversity": float(losses.diversity.detach().cpu().item()),
            "entropy": float(losses.entropy.detach().cpu().item()),
            "distill": float(losses.distill.detach().cpu().item()),
        }
        iterator.set_postfix(total=final_terms["total"])

    after = torch.cat([parameter.detach().flatten().cpu() for parameter in model.parameters()])
    parameter_delta = float(torch.norm(after - before).item())
    return TrainingReport(
        steps=steps,
        initial_loss=first_loss if first_loss is not None else 0.0,
        final_loss=final_terms["total"],
        parameter_delta=parameter_delta,
        loss_terms=final_terms,
    )
