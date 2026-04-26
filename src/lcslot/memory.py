"""Concrete chunk memory storage."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class MemoryEntry:
    text: str
    key: list[float]
    value: list[float]
    timestamp: int
    index: int
    metadata: dict[str, Any] = field(default_factory=dict)


class MemoryBank:
    """Append-only memory bank of concrete text chunks."""

    def __init__(self) -> None:
        self.entries: list[MemoryEntry] = []

    def append(
        self,
        text: str,
        key: list[float],
        value: list[float],
        timestamp: int,
        metadata: dict[str, Any] | None = None,
    ) -> MemoryEntry:
        entry = MemoryEntry(
            text=text,
            key=list(key),
            value=list(value),
            timestamp=timestamp,
            index=len(self.entries),
            metadata=dict(metadata or {}),
        )
        self.entries.append(entry)
        return entry

    def keys(self) -> list[list[float]]:
        return [entry.key for entry in self.entries]

    def values(self) -> list[list[float]]:
        return [entry.value for entry in self.entries]

    def __len__(self) -> int:
        return len(self.entries)
