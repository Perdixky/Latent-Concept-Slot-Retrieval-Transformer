"""Research-grade single-process training engine."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path

import torch
from torch.nn.utils import clip_grad_norm_
from torch.utils.tensorboard import SummaryWriter

from lcslot.checkpoint import CheckpointState, load_checkpoint, save_checkpoint
from lcslot.config import ExperimentConfig
from lcslot.metrics import MetricAverager
from lcslot.optim import build_optimizer
from lcslot.schedulers import build_scheduler
from lcslot.torch_model import LCSlotConfig, LatentConceptSlotRetrievalModel, TrainingBatch


@dataclass(frozen=True)
class EngineReport:
    steps: int
    initial_loss: float
    final_loss: float
    parameter_delta: float
    loss_terms: dict[str, float]
    output_dir: Path
    checkpoint_path: Path
    used_amp: bool
    resumed_from: Path | None = None


class ResearchTrainer:
    """Config-driven trainer with optimizer, scheduler, AMP fallback, and checkpointing."""

    def __init__(self, config: ExperimentConfig, device: str | torch.device | None = None) -> None:
        self.config = config
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        torch.manual_seed(config.trainer.seed)
        self.output_dir = Path(config.paths.output_dir)
        self.checkpoint_path = self.output_dir / config.paths.checkpoint_name
        self.tensorboard_dir = self.output_dir / "tensorboard"
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.tensorboard_dir.mkdir(parents=True, exist_ok=True)

        self.model = LatentConceptSlotRetrievalModel(_to_model_config(config)).to(self.device)
        self.optimizer = build_optimizer(self.model.parameters(), config.optimizer)
        self.scheduler = build_scheduler(self.optimizer, config.scheduler)
        self.use_amp = bool(config.trainer.amp and self.device.type == "cuda")
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.use_amp)

    def train(self, resume_from: str | Path | None = None) -> EngineReport:
        start_step = 0
        resumed_path = Path(resume_from) if resume_from is not None else None
        resumed_state: CheckpointState | None = None
        if resumed_path is not None:
            state = load_checkpoint(
                resumed_path,
                model=self.model,
                optimizer=self.optimizer,
                scheduler=self.scheduler,
                map_location=self.device,
            )
            start_step = state.step
            resumed_state = state

        batch = _batch_to_device(self._build_default_batch(), self.device)
        before = _flatten_parameters(self.model)
        first_loss: float | None = None
        final_terms: dict[str, float] = dict(resumed_state.metrics) if resumed_state is not None else {}
        averager = MetricAverager()

        self.model.train()
        writer = SummaryWriter(log_dir=str(self.tensorboard_dir))
        try:
            for step in range(start_step, self.config.trainer.steps):
                self.optimizer.zero_grad(set_to_none=True)
                step_terms = {}
                for _ in range(self.config.trainer.grad_accumulation_steps):
                    with torch.amp.autocast(self.device.type, enabled=self.use_amp):
                        losses = self.model.training_step(batch)
                        scaled_loss = losses.total / self.config.trainer.grad_accumulation_steps
                    self.scaler.scale(scaled_loss).backward()
                    step_terms = _loss_terms(losses)

                if self.config.trainer.max_grad_norm > 0:
                    self.scaler.unscale_(self.optimizer)
                    clip_grad_norm_(self.model.parameters(), self.config.trainer.max_grad_norm)
                self.scaler.step(self.optimizer)
                self.scaler.update()
                self.scheduler.step()

                global_step = step + 1
                final_terms = step_terms
                if first_loss is None:
                    first_loss = final_terms["total"]
                averager.update(final_terms)
                if global_step % self.config.trainer.log_every == 0:
                    for name, value in final_terms.items():
                        writer.add_scalar(f"loss/{name}", value, global_step)
                    writer.add_scalar("lr", self.optimizer.param_groups[0]["lr"], global_step)
                if global_step % self.config.trainer.checkpoint_every == 0 or global_step == self.config.trainer.steps:
                    save_checkpoint(
                        self.checkpoint_path,
                        model=self.model,
                        optimizer=self.optimizer,
                        scheduler=self.scheduler,
                        state=CheckpointState(
                            step=global_step,
                            metrics=averager.averages(),
                            config=asdict(self.config),
                        ),
                    )
        finally:
            writer.flush()
            writer.close()

        after = _flatten_parameters(self.model)
        return EngineReport(
            steps=self.config.trainer.steps,
            initial_loss=first_loss if first_loss is not None else 0.0,
            final_loss=final_terms.get("total", final_terms.get("loss", 0.0)),
            parameter_delta=float(torch.norm(after - before).cpu().item()),
            loss_terms=final_terms,
            output_dir=self.output_dir,
            checkpoint_path=self.checkpoint_path,
            used_amp=self.use_amp,
            resumed_from=resumed_path,
        )

    def evaluate(self) -> dict[str, float]:
        self.model.eval()
        batch = _batch_to_device(self._build_default_batch(), self.device)
        with torch.no_grad():
            losses = self.model.training_step(batch)
        return _loss_terms(losses)

    def _build_default_batch(self) -> TrainingBatch:
        teacher_logits = torch.full((1, self.config.model.num_answer_classes), -0.3)
        teacher_logits[0, min(2, self.config.model.num_answer_classes - 1)] = 1.8
        return self.model.build_training_example(
            history=[
                "memory bank stores exact concrete details",
                "concept slots update abstract reading state",
                "slot queries retrieve logical support chunks",
                "retrieval context groups by relevance and sorts by time",
                "duplicate chunks across retrieval groups are preserved",
            ],
            question="how should slot retrieval organize support chunks",
            target_label=min(2, self.config.model.num_answer_classes - 1),
            target_support_index=2,
            teacher_logits=teacher_logits,
        )


def _to_model_config(config: ExperimentConfig) -> LCSlotConfig:
    return LCSlotConfig(**config.model.__dict__)


def _batch_to_device(batch: TrainingBatch, device: torch.device) -> TrainingBatch:
    return TrainingBatch(
        history_token_ids=batch.history_token_ids.to(device),
        question_token_ids=batch.question_token_ids.to(device),
        target_label=batch.target_label.to(device),
        timestamps=batch.timestamps.to(device),
        target_support_index=batch.target_support_index.to(device),
        teacher_logits=batch.teacher_logits.to(device) if batch.teacher_logits is not None else None,
    )


def _loss_terms(losses) -> dict[str, float]:
    return {
        "total": float(losses.total.detach().cpu().item()),
        "answer": float(losses.answer.detach().cpu().item()),
        "contrastive": float(losses.contrastive.detach().cpu().item()),
        "budget": float(losses.budget.detach().cpu().item()),
        "diversity": float(losses.diversity.detach().cpu().item()),
        "entropy": float(losses.entropy.detach().cpu().item()),
        "distill": float(losses.distill.detach().cpu().item()),
    }


def _flatten_parameters(model: torch.nn.Module) -> torch.Tensor:
    return torch.cat([parameter.detach().flatten().cpu() for parameter in model.parameters()])
