"""End-to-end reference pipeline."""

from __future__ import annotations

import hashlib

from lcslot.memory import MemoryBank
from lcslot.retrieval import GroupedContextBuilder, RetrievalGroup, SlotDrivenRetriever
from lcslot.slots import ConceptSlots
from lcslot.vector import add, normalize


class LatentConceptSlotRetrievalTransformer:
    """Small deterministic model that demonstrates the architecture's data flow."""

    def __init__(self, slot_count: int, dim: int, top_k: int = 3, retention: float = 0.7) -> None:
        self.dim = dim
        self.memory = MemoryBank()
        self.slots = ConceptSlots.zeros(slot_count=slot_count, dim=dim, retention=retention)
        self.retriever = SlotDrivenRetriever(top_k=top_k)
        self.context_builder = GroupedContextBuilder()

    def observe(self, text: str, timestamp: int | None = None, metadata: dict[str, object] | None = None) -> None:
        embedding = self.encode(text)
        when = len(self.memory.entries) if timestamp is None else timestamp
        self.memory.append(text=text, key=embedding, value=embedding, timestamp=when, metadata=metadata)
        self.slots = self.slots.update(embedding).updated

    def retrieve_for_question(self, question: str) -> list[RetrievalGroup]:
        question_embedding = self.encode(question)
        queries = [normalize(add(slot, question_embedding)) for slot in self.slots.vectors]
        slot_ids = [f"slot-{index}" for index in range(len(queries))]
        return self.retriever.retrieve_groups(queries=queries, memory=self.memory, slot_ids=slot_ids)

    def render_context(self, groups: list[RetrievalGroup]) -> str:
        return self.context_builder.render(groups)

    def encode(self, text: str) -> list[float]:
        vector = [0.0 for _ in range(self.dim)]
        for token in text.lower().split():
            digest = hashlib.sha256(token.encode("utf-8")).digest()
            index = digest[0] % self.dim
            sign = 1.0 if digest[1] % 2 == 0 else -1.0
            vector[index] += sign
        return normalize(vector)
