import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from lcslot.config import (
    ExperimentConfig,
    ModelConfig,
    OptimizerConfig,
    PathsConfig,
    SchedulerConfig,
    TrainerConfig,
)
from lcslot.engine import ResearchTrainer


def _test_config(output_dir: str, steps: int) -> ExperimentConfig:
    return ExperimentConfig(
        model=ModelConfig(vocab_size=128, dim=16, slot_count=2, top_k=1, num_answer_classes=3, transformer_heads=2),
        optimizer=OptimizerConfig(name="adamw", lr=0.003, weight_decay=0.0),
        scheduler=SchedulerConfig(name="warmup_cosine", warmup_steps=1, total_steps=max(2, steps), min_lr_ratio=0.1),
        trainer=TrainerConfig(
            steps=steps,
            grad_accumulation_steps=2,
            max_grad_norm=0.5,
            amp=True,
            seed=31,
            log_every=1,
            checkpoint_every=1,
        ),
        paths=PathsConfig(output_dir=output_dir, checkpoint_name="checkpoint.pt"),
    )


def test_research_trainer_updates_parameters_writes_checkpoint_and_logs():
    trainer = ResearchTrainer(_test_config("runs/test-engine", steps=2))

    report = trainer.train()

    assert report.steps == 2
    assert report.parameter_delta > 0.0
    assert report.checkpoint_path.exists()
    assert (report.output_dir / "tensorboard").exists()
    assert report.loss_terms["total"] > 0.0
    assert report.used_amp is False


def test_research_trainer_resumes_from_checkpoint_and_continues_step_count():
    first = ResearchTrainer(_test_config("runs/test-engine-resume", steps=1)).train()

    resumed = ResearchTrainer(_test_config("runs/test-engine-resume", steps=3)).train(resume_from=first.checkpoint_path)

    assert resumed.steps == 3
    assert resumed.resumed_from == first.checkpoint_path
    assert resumed.parameter_delta > 0.0


def test_research_trainer_resume_noop_reports_checkpoint_metrics():
    first = ResearchTrainer(_test_config("runs/test-engine-noop", steps=1)).train()

    noop = ResearchTrainer(_test_config("runs/test-engine-noop", steps=1)).train(resume_from=first.checkpoint_path)

    assert noop.steps == 1
    assert noop.parameter_delta == 0.0
    assert noop.final_loss > 0.0
