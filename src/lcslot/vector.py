"""Small vector helpers for the dependency-free reference implementation."""

from __future__ import annotations

import math
from collections.abc import Sequence


Vector = list[float]


def _check_same_length(left: Sequence[float], right: Sequence[float]) -> None:
    if len(left) != len(right):
        raise ValueError(f"vector length mismatch: {len(left)} != {len(right)}")


def dot(left: Sequence[float], right: Sequence[float]) -> float:
    _check_same_length(left, right)
    return sum(a * b for a, b in zip(left, right, strict=True))


def add(left: Sequence[float], right: Sequence[float]) -> Vector:
    _check_same_length(left, right)
    return [a + b for a, b in zip(left, right, strict=True)]


def scale(vector: Sequence[float], scalar: float) -> Vector:
    return [scalar * value for value in vector]


def l2_norm(vector: Sequence[float]) -> float:
    return math.sqrt(sum(value * value for value in vector))


def cosine_similarity(left: Sequence[float], right: Sequence[float]) -> float:
    denominator = l2_norm(left) * l2_norm(right)
    if denominator == 0.0:
        return 0.0
    return dot(left, right) / denominator


def softmax(scores: Sequence[float], temperature: float = 1.0) -> Vector:
    if temperature <= 0.0:
        raise ValueError("temperature must be positive")
    if not scores:
        return []
    scaled = [score / temperature for score in scores]
    offset = max(scaled)
    exps = [math.exp(score - offset) for score in scaled]
    total = sum(exps)
    return [value / total for value in exps]


def normalize(vector: Sequence[float]) -> Vector:
    norm = l2_norm(vector)
    if norm == 0.0:
        return [0.0 for _ in vector]
    return [value / norm for value in vector]
