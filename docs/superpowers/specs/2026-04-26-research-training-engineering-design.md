# Research Training Engineering Design

## Goal

Turn the current PyTorch LCSlot prototype into a research-grade training project with configurable optimizers, schedulers, checkpointing, metrics, CLI commands, and reproducible experiments.

## Scope

This phase implements a single-process research training stack:

- Hydra/OmegaConf configuration files for model, optimizer, scheduler, trainer, and experiment paths.
- Optimizer factory with `AdamW` from PyTorch and research optimizers from `pytorch-optimizer` such as `Lion`, `RAdam`, and `AdaBelief`.
- Scheduler factory with constant, warmup cosine, and one-cycle schedules.
- Training engine with gradient accumulation, gradient clipping, AMP when CUDA is available, deterministic seeds, TensorBoard logging, checkpoint save/resume, and structured training reports.
- Evaluation helpers that report answer loss, contrastive loss, retrieval group count, and duplicate preservation behavior.
- Typer CLI for `train`, `eval`, and `inspect-config`.
- Tests for optimizer construction, scheduler behavior, checkpoint resume, trainer parameter updates, and CLI smoke behavior.

This phase intentionally excludes distributed training, DeepSpeed, FSDP, dataset streaming infrastructure, and full experiment tracking backends such as W&B. Those belong in later phases once the model and objectives stabilize.

## Architecture

- `config.py`: dataclass config schema plus OmegaConf loading and merge helpers.
- `optim.py`: optimizer factory and optimizer name validation.
- `schedulers.py`: scheduler factory and warmup cosine implementation.
- `checkpoint.py`: atomic checkpoint save/load helpers for model, optimizer, scheduler, step, and metrics.
- `metrics.py`: metric aggregation and evaluation summaries.
- `engine.py`: reusable research trainer around `LatentConceptSlotRetrievalModel`.
- `cli.py`: Typer app exposing `train`, `eval`, and `inspect-config`.
- `train.py`: thin module entrypoint delegating to CLI/training engine.
- `configs/`: default YAML config tree.

## LCSlot Invariants

The existing architecture invariants stay fixed:

- Concept slots generate retrieval queries.
- Training uses soft retrieval for differentiability.
- Inference and evaluation use hard top-k retrieval.
- Retrieval context is grouped by logical relevance.
- Chunks inside each group are sorted by timestamp.
- Duplicate chunks across groups are preserved and treated as meaningful evidence.

## Error Handling

- Unknown optimizer or scheduler names raise `ValueError` with the supported names.
- Checkpoint resume fails loudly if the checkpoint path does not exist.
- AMP is enabled only when requested and CUDA is available; CPU training falls back to ordinary float32.
- Trainer validates that batch, model, and output paths are consistent before training starts.

## Testing

Tests cover:

- `build_optimizer()` creates PyTorch and `pytorch-optimizer` optimizers.
- Scheduler warmup increases learning rate before cosine decay.
- Checkpoint save/load restores model parameters and step metadata.
- The research trainer updates parameters, writes a checkpoint, and resumes from it.
- CLI config inspection runs without starting training.

## Success Criteria

Running `python -m lcslot.cli train` starts a real training loop with configured optimizer/scheduler/checkpoint/logging behavior. Running the full test suite passes without touching external services.
