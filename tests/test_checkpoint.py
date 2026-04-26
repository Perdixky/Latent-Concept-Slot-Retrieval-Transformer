import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import torch

from lcslot.checkpoint import CheckpointState, load_checkpoint, save_checkpoint
from lcslot.config import OptimizerConfig, SchedulerConfig
from lcslot.optim import build_optimizer
from lcslot.schedulers import build_scheduler
from lcslot.torch_model import LCSlotConfig, LatentConceptSlotRetrievalModel


def test_checkpoint_round_trips_model_optimizer_scheduler_and_metadata():
    torch.manual_seed(19)
    model = LatentConceptSlotRetrievalModel(
        LCSlotConfig(vocab_size=64, dim=8, slot_count=2, top_k=1, num_answer_classes=2, transformer_heads=2)
    )
    optimizer = build_optimizer(model.parameters(), OptimizerConfig(name="adamw", lr=0.001))
    scheduler = build_scheduler(optimizer, SchedulerConfig(name="warmup_cosine", warmup_steps=1, total_steps=3))
    batch = model.build_training_example(["alpha beta", "gamma delta"], "alpha", target_label=1)
    losses = model.training_step(batch)
    losses.total.backward()
    optimizer.step()
    scheduler.step()

    checkpoint_dir = Path("runs/test-checkpoints")
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = checkpoint_dir / "checkpoint.pt"
    save_checkpoint(
        checkpoint_path,
        model=model,
        optimizer=optimizer,
        scheduler=scheduler,
        state=CheckpointState(
            step=7,
            best_metric=0.42,
            metrics={"loss": 1.23},
            config={"optimizer": {"name": "adamw"}},
        ),
    )

    restored = LatentConceptSlotRetrievalModel(
        LCSlotConfig(vocab_size=64, dim=8, slot_count=2, top_k=1, num_answer_classes=2, transformer_heads=2)
    )
    restored_optimizer = build_optimizer(restored.parameters(), OptimizerConfig(name="adamw", lr=0.001))
    restored_scheduler = build_scheduler(
        restored_optimizer,
        SchedulerConfig(name="warmup_cosine", warmup_steps=1, total_steps=3),
    )
    state = load_checkpoint(
        checkpoint_path,
        model=restored,
        optimizer=restored_optimizer,
        scheduler=restored_scheduler,
    )

    assert state.step == 7
    assert state.best_metric == 0.42
    assert state.metrics["loss"] == 1.23
    assert state.config["optimizer"]["name"] == "adamw"
    for left, right in zip(model.parameters(), restored.parameters(), strict=True):
        assert torch.allclose(left, right)
