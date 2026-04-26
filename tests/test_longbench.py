import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from lcslot.longbench import (
    LONG_BENCH_V2_OFFICIAL_QWEN35_4B,
    LongBenchExample,
    LongBenchEvaluator,
    answer_letter,
    exact_choice_accuracy,
    load_longbench_v2,
)
from lcslot.reader import FakeReader


def test_answer_letter_parses_common_multiple_choice_outputs():
    assert answer_letter("Answer: (B)") == "B"
    assert answer_letter("The correct option is d because...") == "D"
    assert answer_letter("A") == "A"
    assert answer_letter("unknown") is None


def test_exact_choice_accuracy_scores_predictions():
    examples = [
        LongBenchExample(id="1", context="ctx", question="q", options={"A": "x", "B": "y"}, answer="B"),
        LongBenchExample(id="2", context="ctx", question="q", options={"A": "x", "C": "z"}, answer="C"),
    ]

    assert exact_choice_accuracy(["B", "A"], examples) == 0.5


def test_evaluator_reports_question_only_lcslot_and_full_context_scores():
    examples = [
        LongBenchExample(
            id="needle",
            context="Filler. The audit token is B. More filler.",
            question="Which option is the audit token?",
            options={"A": "A", "B": "B", "C": "C", "D": "D"},
            answer="B",
        )
    ]
    evaluator = LongBenchEvaluator(reader=FakeReader(answer_by_prompt={"audit token is B": "B"}, default_answer="A"))

    report = evaluator.evaluate(examples, include_full_context=True)

    assert report.question_only_accuracy == 0.0
    assert report.lcslot_accuracy == 1.0
    assert report.full_context_accuracy == 1.0
    assert report.official_comparison.model_id == "Qwen/Qwen3.5-4B"
    assert LONG_BENCH_V2_OFFICIAL_QWEN35_4B.score == 50.0


def test_load_longbench_v2_uses_official_train_split_by_default(monkeypatch):
    calls = {}

    class FakeDatasets:
        @staticmethod
        def load_dataset(name, split):
            calls["name"] = name
            calls["split"] = split
            return [
                {
                    "_id": "sample",
                    "context": "ctx",
                    "question": "q",
                    "choice_A": "a",
                    "choice_B": "b",
                    "choice_C": "c",
                    "choice_D": "d",
                    "answer": "A",
                }
            ]

    monkeypatch.setitem(sys.modules, "datasets", FakeDatasets)

    examples = load_longbench_v2(limit=1)

    assert calls == {"name": "THUDM/LongBench-v2", "split": "train"}
    assert examples[0].options["A"] == "a"
