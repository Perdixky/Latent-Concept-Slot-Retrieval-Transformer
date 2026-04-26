import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import torch

from lcslot.torch_model import LCSlotConfig, LatentConceptSlotRetrievalModel


def test_torch_model_training_step_backpropagates_through_real_parameters():
    torch.manual_seed(7)
    model = LatentConceptSlotRetrievalModel(
        LCSlotConfig(vocab_size=128, dim=16, slot_count=3, top_k=2, num_answer_classes=4)
    )

    batch = model.build_training_example(
        history=[
            "concept slots track architecture constraints",
            "retrieval keeps duplicate logical support chunks",
            "training uses contrastive negatives and distillation",
        ],
        question="how should retrieval preserve logical support",
        target_label=2,
    )

    losses = model.training_step(batch)
    losses.total.backward()

    assert losses.total.requires_grad
    assert losses.answer.item() > 0.0
    assert losses.contrastive.item() > 0.0
    assert model.token_embedding.weight.grad is not None
    assert torch.count_nonzero(model.token_embedding.weight.grad).item() > 0


def test_torch_hard_retrieval_groups_by_relevance_sorts_by_time_and_preserves_duplicates():
    torch.manual_seed(11)
    model = LatentConceptSlotRetrievalModel(
        LCSlotConfig(vocab_size=64, dim=4, slot_count=2, top_k=2, num_answer_classes=2)
    )
    model.memory.clear()
    model.memory.append("early shared", torch.tensor([0.6, 0.6, 0.0, 0.0]), torch.ones(4), timestamp=1)
    model.memory.append("middle training", torch.tensor([0.0, 1.0, 0.0, 0.0]), torch.ones(4), timestamp=2)
    model.memory.append("late architecture", torch.tensor([1.2, 0.1, 0.0, 0.0]), torch.ones(4), timestamp=3)

    groups = model.retrieve_hard_groups(
        queries=torch.tensor([[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]]),
        slot_ids=["architecture", "training"],
    )

    assert groups[0].slot_id == "architecture"
    assert [item.entry.text for item in groups[0].items] == ["early shared", "late architecture"]
    assert [item.entry.text for item in groups[1].items] == ["early shared", "middle training"]
    assert groups[0].items[0].entry.text == groups[1].items[0].entry.text


def test_torch_reader_consumes_question_slots_and_retrieved_values():
    torch.manual_seed(13)
    model = LatentConceptSlotRetrievalModel(
        LCSlotConfig(vocab_size=128, dim=12, slot_count=2, top_k=2, num_answer_classes=3)
    )
    batch = model.build_training_example(
        history=["memory stores details", "slots store abstract concepts"],
        question="what stores abstract concepts",
        target_label=1,
    )

    outputs = model.forward(batch)

    assert outputs.answer_logits.shape == (1, 3)
    assert outputs.soft_retrieved_values.shape == (2, 12)
    assert outputs.slot_state.shape == (2, 12)
