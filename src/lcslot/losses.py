"""Scalar training objectives for the reference architecture."""

from __future__ import annotations

import math
from collections.abc import Sequence

from lcslot.vector import cosine_similarity, dot


EPSILON = 1e-12


def answer_nll(probability: float) -> float:
    if probability < 0.0 or probability > 1.0:
        raise ValueError("probability must be in [0, 1]")
    return -math.log(max(probability, EPSILON))


def budget_loss(selected_count: int, weight: float) -> float:
    if selected_count < 0:
        raise ValueError("selected_count cannot be negative")
    if weight < 0.0:
        raise ValueError("weight cannot be negative")
    return weight * selected_count


def entropy_loss(probabilities: Sequence[float]) -> float:
    total = sum(probabilities)
    if total <= 0.0:
        raise ValueError("probabilities must have positive mass")
    normalized = [max(value / total, EPSILON) for value in probabilities]
    return -sum(value * math.log(value) for value in normalized)


def distillation_kl(teacher: Sequence[float], student: Sequence[float]) -> float:
    if len(teacher) != len(student):
        raise ValueError("teacher and student distributions must have equal length")
    teacher_total = sum(teacher)
    student_total = sum(student)
    if teacher_total <= 0.0 or student_total <= 0.0:
        raise ValueError("distributions must have positive mass")

    loss = 0.0
    for teacher_value, student_value in zip(teacher, student, strict=True):
        p = max(teacher_value / teacher_total, EPSILON)
        q = max(student_value / student_total, EPSILON)
        loss += p * math.log(p / q)
    return loss


def slot_diversity_loss(slots: Sequence[Sequence[float]]) -> float:
    if len(slots) < 2:
        return 0.0
    total = 0.0
    count = 0
    for left_index, left in enumerate(slots):
        for right in slots[left_index + 1 :]:
            similarity = cosine_similarity(left, right)
            total += similarity * similarity
            count += 1
    return total / count


def contrastive_loss(
    query: Sequence[float],
    positive_key: Sequence[float],
    negative_keys: Sequence[Sequence[float]],
    temperature: float = 1.0,
) -> float:
    if temperature <= 0.0:
        raise ValueError("temperature must be positive")
    logits = [dot(query, positive_key) / temperature]
    logits.extend(dot(query, negative) / temperature for negative in negative_keys)
    offset = max(logits)
    exp_values = [math.exp(logit - offset) for logit in logits]
    return -math.log(exp_values[0] / sum(exp_values))
