"""Structured staged training plan for the architecture."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class TrainingPhase:
    name: str
    objective: str
    frozen_components: tuple[str, ...]
    trainable_components: tuple[str, ...]


@dataclass(frozen=True)
class TrainingPlan:
    phases: tuple[TrainingPhase, ...]


def default_training_plan() -> TrainingPlan:
    return TrainingPlan(
        phases=(
            TrainingPhase(
                name="memory_encoder",
                objective="contrastive retrieval with hard negatives",
                frozen_components=("concept_slots", "main_transformer"),
                trainable_components=("key_encoder", "value_encoder"),
            ),
            TrainingPhase(
                name="concept_slots",
                objective="predict future useful chunks and distill full-context teacher state",
                frozen_components=("memory_encoder",),
                trainable_components=("slot_update",),
            ),
            TrainingPhase(
                name="slot_driven_retrieval",
                objective="teacher-guided retrieval of logically necessary support chunks",
                frozen_components=("main_transformer",),
                trainable_components=("query_generator", "slot_update"),
            ),
            TrainingPhase(
                name="end_to_end",
                objective="answer NLL plus distillation, budget, diversity, entropy, and contrastive terms",
                frozen_components=(),
                trainable_components=("all_components",),
            ),
        )
    )
