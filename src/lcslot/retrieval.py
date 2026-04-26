"""Slot-conditioned retrieval and grouped context rendering."""

from __future__ import annotations

from dataclasses import dataclass
from collections.abc import Sequence

from lcslot.memory import MemoryBank, MemoryEntry
from lcslot.vector import dot


@dataclass(frozen=True)
class RetrievedChunk:
    entry: MemoryEntry
    score: float
    query_index: int


@dataclass(frozen=True)
class RetrievalGroup:
    slot_id: str
    relevance: float
    items: list[RetrievedChunk]


class SlotDrivenRetriever:
    def __init__(self, top_k: int = 3) -> None:
        if top_k <= 0:
            raise ValueError("top_k must be positive")
        self.top_k = top_k

    def retrieve_groups(
        self,
        queries: Sequence[Sequence[float]],
        memory: MemoryBank,
        slot_ids: Sequence[str] | None = None,
    ) -> list[RetrievalGroup]:
        ids = list(slot_ids or [f"slot-{index}" for index in range(len(queries))])
        if len(ids) != len(queries):
            raise ValueError("slot_ids length must match queries length")

        groups = []
        for query_index, query in enumerate(queries):
            scored = [
                RetrievedChunk(entry=entry, score=dot(query, entry.key), query_index=query_index)
                for entry in memory.entries
            ]
            top = sorted(scored, key=lambda item: (-item.score, item.entry.timestamp, item.entry.index))[: self.top_k]
            chronological = sorted(top, key=lambda item: (item.entry.timestamp, item.entry.index))
            relevance = max((item.score for item in top), default=float("-inf"))
            groups.append(RetrievalGroup(slot_id=ids[query_index], relevance=relevance, items=chronological))

        return sorted(groups, key=lambda group: (-group.relevance, group.slot_id))


class GroupedContextBuilder:
    def render(self, groups: Sequence[RetrievalGroup]) -> str:
        lines: list[str] = []
        for group in groups:
            lines.append(f"[group slot={group.slot_id} relevance={group.relevance:.4f}]")
            for item in group.items:
                lines.append(
                    f"[chunk index={item.entry.index} time={item.entry.timestamp} "
                    f"score={item.score:.4f} query={item.query_index}] {item.entry.text}"
                )
        return "\n".join(lines)
