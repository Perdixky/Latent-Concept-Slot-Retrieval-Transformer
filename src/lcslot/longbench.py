"""LongBench v2 style evaluation for LCSlot reader integration."""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from lcslot.pipeline import LatentConceptSlotRetrievalTransformer
from lcslot.reader import ReaderRequest


@dataclass(frozen=True)
class OfficialBenchmark:
    model_id: str
    benchmark: str
    score: float
    source: str
    note: str


LONG_BENCH_V2_OFFICIAL_QWEN35_4B = OfficialBenchmark(
    model_id="Qwen/Qwen3.5-4B",
    benchmark="LongBench v2",
    score=50.0,
    source="https://huggingface.co/Qwen/Qwen3.5-4B",
    note="Official model-card score. Local LCSlot scores are not the same protocol unless full_context mode is used.",
)


@dataclass(frozen=True)
class LongBenchExample:
    id: str
    context: str
    question: str
    options: Mapping[str, str]
    answer: str


@dataclass(frozen=True)
class LongBenchPrediction:
    example_id: str
    expected: str
    question_only: str | None
    lcslot: str | None
    full_context: str | None = None


@dataclass(frozen=True)
class LongBenchReport:
    examples: int
    question_only_accuracy: float
    lcslot_accuracy: float
    full_context_accuracy: float | None
    official_comparison: OfficialBenchmark
    predictions: list[LongBenchPrediction] = field(default_factory=list)


def answer_letter(text: str) -> str | None:
    stripped = text.strip().upper()
    if stripped in {"A", "B", "C", "D", "E"}:
        return stripped
    patterns = [
        r"(?:ANSWER|OPTION|CHOICE)\s*(?:IS|:)?\s*\(?([A-E])\)?",
        r"\(([A-E])\)",
        r"\b([A-E])\b",
    ]
    for pattern in patterns:
        match = re.search(pattern, stripped)
        if match:
            return match.group(1)
    return None


def exact_choice_accuracy(predictions: Sequence[str | None], examples: Sequence[LongBenchExample]) -> float:
    if not examples:
        return 0.0
    correct = sum((prediction or "").upper() == example.answer.upper() for prediction, example in zip(predictions, examples))
    return correct / len(examples)


class LongBenchEvaluator:
    def __init__(
        self,
        reader,
        *,
        slot_count: int = 4,
        dim: int = 64,
        top_k: int = 3,
        chunk_words: int = 160,
    ) -> None:
        self.reader = reader
        self.slot_count = slot_count
        self.dim = dim
        self.top_k = top_k
        self.chunk_words = chunk_words

    def evaluate(self, examples: Sequence[LongBenchExample], *, include_full_context: bool = False) -> LongBenchReport:
        question_only: list[str | None] = []
        lcslot: list[str | None] = []
        full_context: list[str | None] = []
        rows: list[LongBenchPrediction] = []

        for example in examples:
            bare = self.reader.generate(
                ReaderRequest(question=example.question, options=example.options)
            )
            bare_letter = answer_letter(bare.text)
            question_only.append(bare_letter)

            lcslot_response = self.reader.generate(self._lcslot_request(example))
            lcslot_letter = answer_letter(lcslot_response.text)
            lcslot.append(lcslot_letter)

            full_letter = None
            if include_full_context:
                full_response = self.reader.generate(
                    ReaderRequest(question=example.question, context=example.context, options=example.options)
                )
                full_letter = answer_letter(full_response.text)
                full_context.append(full_letter)

            rows.append(
                LongBenchPrediction(
                    example_id=example.id,
                    expected=example.answer.upper(),
                    question_only=bare_letter,
                    lcslot=lcslot_letter,
                    full_context=full_letter,
                )
            )

        full_accuracy = exact_choice_accuracy(full_context, examples) if include_full_context else None
        return LongBenchReport(
            examples=len(examples),
            question_only_accuracy=exact_choice_accuracy(question_only, examples),
            lcslot_accuracy=exact_choice_accuracy(lcslot, examples),
            full_context_accuracy=full_accuracy,
            official_comparison=LONG_BENCH_V2_OFFICIAL_QWEN35_4B,
            predictions=rows,
        )

    def _lcslot_request(self, example: LongBenchExample) -> ReaderRequest:
        pipeline = LatentConceptSlotRetrievalTransformer(
            slot_count=self.slot_count,
            dim=self.dim,
            top_k=self.top_k,
        )
        for timestamp, chunk in enumerate(chunk_text(example.context, words_per_chunk=self.chunk_words)):
            pipeline.observe(chunk, timestamp=timestamp)
        groups = pipeline.retrieve_for_question(example.question)
        return ReaderRequest(question=example.question, retrieval_groups=groups, options=example.options)


def chunk_text(text: str, *, words_per_chunk: int) -> list[str]:
    if words_per_chunk <= 0:
        raise ValueError("words_per_chunk must be positive")
    words = text.split()
    if not words:
        return [""]
    return [" ".join(words[index : index + words_per_chunk]) for index in range(0, len(words), words_per_chunk)]


def load_longbench_v2(split: str = "train", *, limit: int | None = None) -> list[LongBenchExample]:
    from datasets import load_dataset

    dataset = load_dataset("THUDM/LongBench-v2", split=split)
    examples = [_example_from_mapping(row, fallback_id=str(index)) for index, row in enumerate(dataset)]
    if limit is not None:
        return examples[:limit]
    return examples


def load_longbench_jsonl(path: Path) -> list[LongBenchExample]:
    import json

    examples: list[LongBenchExample] = []
    with path.open("r", encoding="utf-8") as handle:
        for index, line in enumerate(handle):
            if line.strip():
                examples.append(_example_from_mapping(json.loads(line), fallback_id=str(index)))
    return examples


def _example_from_mapping(row: Mapping[str, Any], *, fallback_id: str) -> LongBenchExample:
    options = _options_from_mapping(row)
    answer = str(row.get("answer") or row.get("label") or row.get("gold") or "").strip().upper()
    return LongBenchExample(
        id=str(row.get("id") or row.get("_id") or row.get("qid") or fallback_id),
        context=str(row.get("context") or row.get("input") or row.get("passage") or ""),
        question=str(row.get("question") or row.get("query") or ""),
        options=options,
        answer=answer_letter(answer) or answer[:1],
    )


def _options_from_mapping(row: Mapping[str, Any]) -> dict[str, str]:
    raw = row.get("options") or row.get("choices")
    if isinstance(raw, Mapping):
        return {str(key).upper(): str(value) for key, value in raw.items()}
    if isinstance(raw, list):
        return {chr(ord("A") + index): str(value) for index, value in enumerate(raw)}

    options: dict[str, str] = {}
    for letter in ["A", "B", "C", "D", "E"]:
        for key in [letter, f"choice_{letter}", f"option_{letter}", f"choice{letter}", f"option{letter}"]:
            if key in row:
                options[letter] = str(row[key])
                break
    return options


def iter_predictions(report: LongBenchReport) -> Iterable[LongBenchPrediction]:
    return iter(report.predictions)
