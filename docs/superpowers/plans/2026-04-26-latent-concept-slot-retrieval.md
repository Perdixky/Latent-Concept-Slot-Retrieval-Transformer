# Latent Concept Slot Retrieval Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a tested PyTorch implementation of the Latent Concept Slot Retrieval Transformer data flow and training objectives.

**Architecture:** Implement focused Python modules under `src/lcslot`. Tests drive memory storage, slot update, slot-driven retrieval, grouped context ordering without deduplication, losses, the end-to-end pipeline, PyTorch forward/backward behavior, and the optimizer loop.

**Tech Stack:** Python 3.13+, PyTorch, NumPy, pytest, tqdm, `uv`, git.

---

### Task 1: Project Scaffold

**Files:**
- Create: `pyproject.toml`
- Create: `README.md`
- Create: `src/lcslot/__init__.py`
- Create: `tests/__init__.py`

- [ ] **Step 1: Write scaffold files**

Create package metadata with no third-party dependencies and document the reference scope.

- [ ] **Step 2: Run import check**

Run: `python -m unittest discover -s tests -v`
Expected: no tests discovered or all existing tests pass.

### Task 2: Memory and Vector Behavior

**Files:**
- Create: `tests/test_memory.py`
- Create: `src/lcslot/vector.py`
- Create: `src/lcslot/memory.py`

- [ ] **Step 1: Write failing tests**

Test that `MemoryBank.append()` stores raw text, key, value, timestamp, insertion index, and metadata.

- [ ] **Step 2: Run the test to verify RED**

Run: `python -m unittest tests.test_memory -v`
Expected: import failure for missing modules.

- [ ] **Step 3: Implement minimal vector and memory code**

Add `dot`, `softmax`, `cosine_similarity`, `MemoryEntry`, and `MemoryBank`.

- [ ] **Step 4: Run the test to verify GREEN**

Run: `python -m unittest tests.test_memory -v`
Expected: PASS.

### Task 3: Slot Update

**Files:**
- Create: `tests/test_slots.py`
- Create: `src/lcslot/slots.py`

- [ ] **Step 1: Write failing tests**

Test sparse assignment and gated update behavior.

- [ ] **Step 2: Run the test to verify RED**

Run: `python -m unittest tests.test_slots -v`
Expected: import failure or missing `ConceptSlots`.

- [ ] **Step 3: Implement minimal slot code**

Add deterministic concept slots with softmax assignment and retention gate.

- [ ] **Step 4: Run the test to verify GREEN**

Run: `python -m unittest tests.test_slots -v`
Expected: PASS.

### Task 4: Slot-Driven Retrieval

**Files:**
- Create: `tests/test_retrieval.py`
- Create: `src/lcslot/retrieval.py`

- [ ] **Step 1: Write failing tests**

Test relevance-ordered groups, chronological order inside groups, and duplicate preservation.

- [ ] **Step 2: Run the test to verify RED**

Run: `python -m unittest tests.test_retrieval -v`
Expected: import failure or missing retrieval classes.

- [ ] **Step 3: Implement retrieval**

Add `RetrievedChunk`, `RetrievalGroup`, `SlotDrivenRetriever`, and `GroupedContextBuilder`.

- [ ] **Step 4: Run the test to verify GREEN**

Run: `python -m unittest tests.test_retrieval -v`
Expected: PASS.

### Task 5: Losses and Training Plan

**Files:**
- Create: `tests/test_losses.py`
- Create: `src/lcslot/losses.py`
- Create: `src/lcslot/training_plan.py`

- [ ] **Step 1: Write failing tests**

Test budget, diversity, entropy, KL distillation, NLL, and contrastive loss values.

- [ ] **Step 2: Run the test to verify RED**

Run: `python -m unittest tests.test_losses -v`
Expected: import failure or missing functions.

- [ ] **Step 3: Implement losses**

Add stable scalar functions and a structured staged training plan.

- [ ] **Step 4: Run the test to verify GREEN**

Run: `python -m unittest tests.test_losses -v`
Expected: PASS.

### Task 6: End-to-End Pipeline and Demo

**Files:**
- Create: `tests/test_pipeline.py`
- Create: `src/lcslot/pipeline.py`
- Create: `src/lcslot/train.py`

- [ ] **Step 1: Write failing pipeline test**

Test observing history, updating memory/slots, retrieving grouped context, and rendering without deduplication.

- [ ] **Step 2: Run the test to verify RED**

Run: `python -m unittest tests.test_pipeline -v`
Expected: import failure or missing pipeline class.

- [ ] **Step 3: Implement pipeline and CLI demo**

Add `LatentConceptSlotRetrievalTransformer` and `python -m lcslot.train`.

- [ ] **Step 4: Run all tests and demo**

Run: `python -m unittest discover -s tests -v`
Run: `python -m lcslot.train`
Expected: tests pass and demo prints grouped retrieved context.

### Task 7: PyTorch Model and Training Loop

**Files:**
- Create: `tests/test_torch_model.py`
- Create: `tests/test_training_loop.py`
- Create: `src/lcslot/torch_model.py`
- Create: `src/lcslot/trainer.py`
- Modify: `src/lcslot/train.py`

- [ ] **Step 1: Write failing PyTorch model tests**

Test that a training step produces differentiable losses, gradients reach token embeddings, hard retrieval keeps duplicate chunks across groups, and the Transformer reader consumes question, slots, and retrieved values.

- [ ] **Step 2: Run tests to verify RED**

Run: `.\.venv\Scripts\python.exe -m pytest tests/test_torch_model.py -q -p no:cacheprovider`
Expected: FAIL with missing `lcslot.torch_model`.

- [ ] **Step 3: Implement trainable model**

Add `LCSlotConfig`, `TorchMemoryBank`, `LatentConceptSlotRetrievalModel`, differentiable soft retrieval, hard grouped retrieval, and full loss bundle.

- [ ] **Step 4: Run tests to verify GREEN**

Run: `.\.venv\Scripts\python.exe -m pytest tests/test_torch_model.py -q -p no:cacheprovider`
Expected: PASS.

- [ ] **Step 5: Write failing training loop test**

Test that `train_toy_model()` runs optimizer steps, reports loss terms, and changes parameters.

- [ ] **Step 6: Implement optimizer loop**

Add `trainer.py` with `AdamW`, deterministic toy batch, optional tqdm progress, and a structured report.

- [ ] **Step 7: Run training loop test**

Run: `.\.venv\Scripts\python.exe -m pytest tests/test_training_loop.py -q -p no:cacheprovider`
Expected: PASS.
