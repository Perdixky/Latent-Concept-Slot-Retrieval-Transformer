import sys
import types
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from lcslot.memory import MemoryBank
from lcslot.reader import FakeReader, HFLocalReader, PromptRenderer, ReaderRequest
from lcslot.retrieval import RetrievedChunk, RetrievalGroup


def test_prompt_renderer_preserves_duplicate_chunks_from_retrieval_groups():
    bank = MemoryBank()
    repeated = bank.append("duplicate evidence: code is BLUE-17", [1.0], [1.0], timestamp=2)
    group_a = RetrievalGroup(
        slot_id="slot-a",
        relevance=0.9,
        items=[RetrievedChunk(entry=repeated, score=0.9, query_index=0)],
    )
    group_b = RetrievalGroup(
        slot_id="slot-b",
        relevance=0.8,
        items=[RetrievedChunk(entry=repeated, score=0.8, query_index=1)],
    )

    prompt = PromptRenderer().render(
        ReaderRequest(question="What is the code?", retrieval_groups=[group_a, group_b])
    )

    assert prompt.count("duplicate evidence: code is BLUE-17") == 2
    assert prompt.index("[retrieval_group slot=slot-a") < prompt.index("[retrieval_group slot=slot-b")
    assert "Question:\nWhat is the code?" in prompt


def test_fake_reader_generates_from_rendered_prompt():
    reader = FakeReader(answer="B")
    response = reader.generate(ReaderRequest(question="Choose A or B.", context="The answer is B."))

    assert response.text == "B"
    assert "The answer is B." in response.prompt
    assert response.model_id == "fake-reader"


def test_hf_reader_uses_4bit_bitsandbytes_config(monkeypatch):
    captured: dict[str, object] = {}

    class StubTokenizer:
        @classmethod
        def from_pretrained(cls, model_id: str, **kwargs):
            return cls()

    class StubModel:
        @classmethod
        def from_pretrained(cls, model_id: str, **kwargs):
            captured.update(kwargs)
            return cls()

        def eval(self):
            return None

    class StubBitsAndBytesConfig:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

    monkeypatch.setitem(
        sys.modules,
        "transformers",
        types.SimpleNamespace(
            AutoModelForCausalLM=StubModel,
            AutoTokenizer=StubTokenizer,
            BitsAndBytesConfig=StubBitsAndBytesConfig,
        ),
    )

    HFLocalReader(quantization="4bit")._load()

    quantization_config = captured["quantization_config"]
    assert quantization_config.kwargs["load_in_4bit"] is True
    assert captured["device_map"] == "auto"
