"""Latent concept slot state and update logic."""

from __future__ import annotations

from dataclasses import dataclass

from lcslot.vector import dot, softmax


@dataclass(frozen=True)
class SlotUpdateResult:
    updated: "ConceptSlots"
    assignments: list[float]


@dataclass(frozen=True)
class ConceptSlots:
    vectors: list[list[float]]
    retention: float = 0.7

    @classmethod
    def zeros(cls, slot_count: int, dim: int, retention: float = 0.7) -> "ConceptSlots":
        if slot_count <= 0:
            raise ValueError("slot_count must be positive")
        if dim <= 0:
            raise ValueError("dim must be positive")
        vectors = []
        for slot_index in range(slot_count):
            vector = [0.0 for _ in range(dim)]
            vector[slot_index % dim] = 1.0
            vectors.append(vector)
        return cls(vectors=vectors, retention=retention)

    def update(self, chunk_embedding: list[float]) -> SlotUpdateResult:
        if not self.vectors:
            raise ValueError("at least one slot is required")
        if not 0.0 <= self.retention <= 1.0:
            raise ValueError("retention must be in [0, 1]")

        scores = [dot(slot, chunk_embedding) for slot in self.vectors]
        assignments = softmax(scores)
        update_rate = 1.0 - self.retention
        updated_vectors = []

        for assignment, old in zip(assignments, self.vectors, strict=True):
            delta = [update_rate * assignment * value for value in chunk_embedding]
            updated_vectors.append([old_value + delta_value for old_value, delta_value in zip(old, delta, strict=True)])

        return SlotUpdateResult(
            updated=ConceptSlots(vectors=updated_vectors, retention=self.retention),
            assignments=assignments,
        )
