# Research Training Engineering Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Upgrade LCSlot from a prototype training loop to a research-grade PyTorch training project.

**Architecture:** Add focused modules for config loading, optimizer creation, scheduler creation, checkpointing, metrics, engine orchestration, and CLI commands while preserving the LCSlot model and retrieval invariants.

**Tech Stack:** Python 3.13, PyTorch, pytorch-optimizer, Hydra/OmegaConf, Typer, Rich, TensorBoard, pytest, uv.

---

### Task 1: Dependencies and Config Schema

**Files:**
- Modify: `pyproject.toml`
- Create: `src/lcslot/config.py`
- Create: `configs/train.yaml`
- Create: `configs/model/base.yaml`
- Create: `configs/optimizer/adamw.yaml`
- Create: `configs/optimizer/lion.yaml`
- Create: `configs/scheduler/cosine.yaml`
- Test: `tests/test_config.py`

- [ ] **Step 1: Install dependencies**

Run: `uv add hydra-core omegaconf typer rich tensorboard pytorch-optimizer`

- [ ] **Step 2: Write failing config tests**

Test loading the default config and overriding optimizer names.

- [ ] **Step 3: Implement config schema and YAML files**

Add dataclasses and `load_config()`.

- [ ] **Step 4: Run config tests**

Run: `.\.venv\Scripts\python.exe -m pytest tests/test_config.py -q -p no:cacheprovider`

### Task 2: Optimizers and Schedulers

**Files:**
- Create: `src/lcslot/optim.py`
- Create: `src/lcslot/schedulers.py`
- Test: `tests/test_optimizers.py`

- [ ] **Step 1: Write failing optimizer/scheduler tests**

Test `adamw`, `lion`, invalid optimizer, and warmup cosine LR behavior.

- [ ] **Step 2: Implement factories**

Add `build_optimizer()` and `build_scheduler()`.

- [ ] **Step 3: Run tests**

Run: `.\.venv\Scripts\python.exe -m pytest tests/test_optimizers.py -q -p no:cacheprovider`

### Task 3: Checkpoint and Metrics

**Files:**
- Create: `src/lcslot/checkpoint.py`
- Create: `src/lcslot/metrics.py`
- Test: `tests/test_checkpoint.py`

- [ ] **Step 1: Write failing checkpoint tests**

Test model/optimizer/scheduler state and metadata round trip.

- [ ] **Step 2: Implement save/load helpers**

Add atomic checkpoint writing and strict resume loading.

- [ ] **Step 3: Run tests**

Run: `.\.venv\Scripts\python.exe -m pytest tests/test_checkpoint.py -q -p no:cacheprovider`

### Task 4: Research Engine

**Files:**
- Create: `src/lcslot/engine.py`
- Modify: `src/lcslot/trainer.py`
- Test: `tests/test_engine.py`

- [ ] **Step 1: Write failing engine tests**

Test gradient accumulation, clipping, checkpoint writing, resume, and parameter movement.

- [ ] **Step 2: Implement engine**

Add `ResearchTrainer`, AMP fallback, TensorBoard logging, and deterministic toy batch creation.

- [ ] **Step 3: Run engine tests**

Run: `.\.venv\Scripts\python.exe -m pytest tests/test_engine.py -q -p no:cacheprovider`

### Task 5: CLI and Documentation

**Files:**
- Create: `src/lcslot/cli.py`
- Modify: `src/lcslot/train.py`
- Modify: `README.md`
- Test: `tests/test_cli.py`

- [ ] **Step 1: Write failing CLI tests**

Test `inspect-config` and a one-step train smoke run.

- [ ] **Step 2: Implement Typer CLI**

Add `train`, `eval`, and `inspect-config`.

- [ ] **Step 3: Run CLI and full tests**

Run:

```powershell
.\.venv\Scripts\python.exe -m pytest -q -p no:cacheprovider
$env:PYTHONPATH='src'; .\.venv\Scripts\python.exe -m lcslot.cli inspect-config
$env:PYTHONPATH='src'; .\.venv\Scripts\python.exe -m lcslot.cli train --steps 2
```
