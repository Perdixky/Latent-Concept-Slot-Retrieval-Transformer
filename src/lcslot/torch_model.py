"""PyTorch implementation of latent concept slot driven retrieval."""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass, field
from typing import Any

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from lcslot.retrieval import RetrievedChunk, RetrievalGroup


@dataclass(frozen=True)
class LCSlotConfig:
    vocab_size: int = 4096
    dim: int = 128
    slot_count: int = 8
    top_k: int = 4
    max_length: int = 32
    num_answer_classes: int = 8
    transformer_heads: int = 2
    transformer_layers: int = 1
    retention: float = 0.7
    answer_weight: float = 1.0
    contrastive_weight: float = 0.25
    budget_weight: float = 0.01
    diversity_weight: float = 0.01
    entropy_weight: float = 0.01
    distill_weight: float = 0.1


@dataclass(frozen=True)
class TorchMemoryEntry:
    text: str
    key: Tensor
    value: Tensor
    timestamp: int
    index: int
    metadata: dict[str, Any] = field(default_factory=dict)


class TorchMemoryBank:
    """Append-only tensor memory for hard retrieval demos and inference."""

    def __init__(self) -> None:
        self.entries: list[TorchMemoryEntry] = []

    def append(
        self,
        text: str,
        key: Tensor,
        value: Tensor,
        timestamp: int,
        metadata: dict[str, Any] | None = None,
    ) -> TorchMemoryEntry:
        entry = TorchMemoryEntry(
            text=text,
            key=key.detach().clone(),
            value=value.detach().clone(),
            timestamp=timestamp,
            index=len(self.entries),
            metadata=dict(metadata or {}),
        )
        self.entries.append(entry)
        return entry

    def clear(self) -> None:
        self.entries.clear()

    def key_tensor(self) -> Tensor:
        if not self.entries:
            raise ValueError("memory bank is empty")
        return torch.stack([entry.key for entry in self.entries], dim=0)

    def value_tensor(self) -> Tensor:
        if not self.entries:
            raise ValueError("memory bank is empty")
        return torch.stack([entry.value for entry in self.entries], dim=0)


@dataclass(frozen=True)
class TrainingBatch:
    history_token_ids: Tensor
    question_token_ids: Tensor
    target_label: Tensor
    timestamps: Tensor
    target_support_index: Tensor
    teacher_logits: Tensor | None = None


@dataclass(frozen=True)
class ForwardOutputs:
    answer_logits: Tensor
    slot_state: Tensor
    memory_keys: Tensor
    memory_values: Tensor
    queries: Tensor
    retrieval_scores: Tensor
    retrieval_weights: Tensor
    soft_retrieved_values: Tensor
    assignment_history: Tensor


@dataclass(frozen=True)
class LossBundle:
    total: Tensor
    answer: Tensor
    contrastive: Tensor
    budget: Tensor
    diversity: Tensor
    entropy: Tensor
    distill: Tensor


class LatentConceptSlotRetrievalModel(nn.Module):
    """Trainable LCSlot model with soft retrieval training and hard retrieval inference."""

    def __init__(self, config: LCSlotConfig) -> None:
        super().__init__()
        if config.dim % config.transformer_heads != 0:
            raise ValueError("dim must be divisible by transformer_heads")
        if not 0.0 <= config.retention <= 1.0:
            raise ValueError("retention must be in [0, 1]")

        self.config = config
        self.memory = TorchMemoryBank()

        self.token_embedding = nn.Embedding(config.vocab_size, config.dim, padding_idx=0)
        self.key_encoder = nn.Linear(config.dim, config.dim)
        self.value_encoder = nn.Linear(config.dim, config.dim)
        self.input_projection = nn.Linear(config.dim, config.dim)
        self.slot_key = nn.Linear(config.dim, config.dim)
        self.slot_update_cell = nn.GRUCell(config.dim, config.dim)
        self.query_generator = nn.Sequential(
            nn.Linear(config.dim * 2, config.dim),
            nn.GELU(),
            nn.Linear(config.dim, config.dim),
        )
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=config.dim,
            nhead=config.transformer_heads,
            dim_feedforward=config.dim * 4,
            batch_first=True,
        )
        self.reader = nn.TransformerEncoder(encoder_layer, num_layers=config.transformer_layers)
        self.answer_head = nn.Linear(config.dim, config.num_answer_classes)
        self.initial_slots = nn.Parameter(torch.randn(config.slot_count, config.dim) * 0.02)

    def build_training_example(
        self,
        history: list[str],
        question: str,
        target_label: int,
        target_support_index: int | None = None,
        teacher_logits: Tensor | None = None,
    ) -> TrainingBatch:
        if not history:
            raise ValueError("history must contain at least one chunk")
        support_index = len(history) - 1 if target_support_index is None else target_support_index
        if support_index < 0 or support_index >= len(history):
            raise ValueError("target_support_index is out of range")

        return TrainingBatch(
            history_token_ids=torch.tensor([self.tokenize(text) for text in history], dtype=torch.long),
            question_token_ids=torch.tensor([self.tokenize(question)], dtype=torch.long),
            target_label=torch.tensor([target_label], dtype=torch.long),
            timestamps=torch.arange(1, len(history) + 1, dtype=torch.long),
            target_support_index=torch.tensor(support_index, dtype=torch.long),
            teacher_logits=teacher_logits,
        )

    def tokenize(self, text: str) -> list[int]:
        token_ids = []
        for token in text.lower().split()[: self.config.max_length]:
            digest = hashlib.sha256(token.encode("utf-8")).digest()
            token_ids.append(digest[0] % (self.config.vocab_size - 1) + 1)
        token_ids.extend([0] * (self.config.max_length - len(token_ids)))
        return token_ids

    def observe(self, text: str, timestamp: int | None = None, metadata: dict[str, Any] | None = None) -> None:
        with torch.no_grad():
            token_ids = torch.tensor([self.tokenize(text)], dtype=torch.long, device=self.initial_slots.device)
            encoded = self.encode_tokens(token_ids).squeeze(0)
            key = self.key_encoder(encoded)
            value = self.value_encoder(encoded)
            self.memory.append(
                text=text,
                key=key.cpu(),
                value=value.cpu(),
                timestamp=len(self.memory.entries) + 1 if timestamp is None else timestamp,
                metadata=metadata,
            )

    def encode_tokens(self, token_ids: Tensor) -> Tensor:
        token_ids = token_ids.to(self.initial_slots.device)
        embeddings = self.token_embedding(token_ids)
        mask = token_ids.ne(0).unsqueeze(-1)
        summed = (embeddings * mask).sum(dim=1)
        counts = mask.sum(dim=1).clamp_min(1)
        return summed / counts

    def update_slots(self, history_vectors: Tensor) -> tuple[Tensor, Tensor]:
        slots = self.initial_slots
        assignments = []
        for chunk_vector in history_vectors:
            incoming = self.input_projection(chunk_vector)
            scores = torch.matmul(self.slot_key(slots), incoming)
            assignment = torch.softmax(scores, dim=0)
            update_inputs = assignment.unsqueeze(-1) * incoming.unsqueeze(0)
            proposed = self.slot_update_cell(update_inputs, slots)
            slots = self.config.retention * slots + (1.0 - self.config.retention) * proposed
            assignments.append(assignment)
        return slots, torch.stack(assignments, dim=0)

    def forward(self, batch: TrainingBatch) -> ForwardOutputs:
        history_vectors = self.encode_tokens(batch.history_token_ids)
        question_vector = self.encode_tokens(batch.question_token_ids)
        memory_keys = self.key_encoder(history_vectors)
        memory_values = self.value_encoder(history_vectors)
        slot_state, assignment_history = self.update_slots(history_vectors)

        question_repeated = question_vector.expand(slot_state.shape[0], -1)
        queries = self.query_generator(torch.cat([slot_state, question_repeated], dim=-1))
        retrieval_scores = torch.matmul(queries, memory_keys.T) / math.sqrt(self.config.dim)
        retrieval_weights = torch.softmax(retrieval_scores, dim=-1)
        soft_retrieved_values = torch.matmul(retrieval_weights, memory_values)

        reader_input = torch.cat([question_vector, slot_state, soft_retrieved_values], dim=0).unsqueeze(0)
        reader_output = self.reader(reader_input)
        answer_logits = self.answer_head(reader_output[:, 0, :])

        return ForwardOutputs(
            answer_logits=answer_logits,
            slot_state=slot_state,
            memory_keys=memory_keys,
            memory_values=memory_values,
            queries=queries,
            retrieval_scores=retrieval_scores,
            retrieval_weights=retrieval_weights,
            soft_retrieved_values=soft_retrieved_values,
            assignment_history=assignment_history,
        )

    def training_step(self, batch: TrainingBatch) -> LossBundle:
        outputs = self.forward(batch)
        answer = F.cross_entropy(outputs.answer_logits, batch.target_label.to(outputs.answer_logits.device))

        query = outputs.queries.mean(dim=0, keepdim=True)
        labels = batch.target_support_index.to(outputs.memory_keys.device).reshape(1)
        contrastive = F.cross_entropy(torch.matmul(query, outputs.memory_keys.T), labels)

        selected_mass = outputs.retrieval_weights.topk(k=min(self.config.top_k, outputs.retrieval_weights.shape[-1]), dim=-1).values.sum()
        budget = selected_mass * self.config.budget_weight
        diversity = self._slot_diversity(outputs.slot_state)
        entropy = -(outputs.assignment_history.clamp_min(1e-12) * outputs.assignment_history.clamp_min(1e-12).log()).sum(dim=-1).mean()

        if batch.teacher_logits is None:
            distill = outputs.answer_logits.sum() * 0.0
        else:
            teacher = batch.teacher_logits.to(outputs.answer_logits.device)
            distill = F.kl_div(
                F.log_softmax(outputs.answer_logits, dim=-1),
                F.softmax(teacher, dim=-1),
                reduction="batchmean",
            )

        total = (
            self.config.answer_weight * answer
            + self.config.contrastive_weight * contrastive
            + budget
            + self.config.diversity_weight * diversity
            + self.config.entropy_weight * entropy
            + self.config.distill_weight * distill
        )
        return LossBundle(
            total=total,
            answer=answer,
            contrastive=contrastive,
            budget=budget,
            diversity=diversity,
            entropy=entropy,
            distill=distill,
        )

    def retrieve_hard_groups(self, queries: Tensor, slot_ids: list[str] | None = None) -> list[RetrievalGroup]:
        if not self.memory.entries:
            return []
        query_tensor = queries.detach().cpu()
        keys = self.memory.key_tensor().to(query_tensor)
        ids = slot_ids or [f"slot-{index}" for index in range(query_tensor.shape[0])]
        if len(ids) != query_tensor.shape[0]:
            raise ValueError("slot_ids length must match query count")

        groups: list[RetrievalGroup] = []
        for query_index, query in enumerate(query_tensor):
            scores = torch.mv(keys, query)
            selected_indices = torch.topk(scores, k=min(self.config.top_k, scores.numel())).indices.tolist()
            items = [
                RetrievedChunk(
                    entry=self.memory.entries[index],
                    score=float(scores[index].item()),
                    query_index=query_index,
                )
                for index in selected_indices
            ]
            chronological = sorted(items, key=lambda item: (item.entry.timestamp, item.entry.index))
            relevance = max((item.score for item in items), default=float("-inf"))
            groups.append(RetrievalGroup(slot_id=ids[query_index], relevance=relevance, items=chronological))

        return sorted(groups, key=lambda group: (-group.relevance, group.slot_id))

    def _slot_diversity(self, slots: Tensor) -> Tensor:
        normalized = F.normalize(slots, dim=-1)
        similarity = torch.matmul(normalized, normalized.T)
        mask = ~torch.eye(slots.shape[0], dtype=torch.bool, device=slots.device)
        return similarity[mask].pow(2).mean()
