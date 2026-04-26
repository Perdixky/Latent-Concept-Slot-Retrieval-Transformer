# Qwen3.5 HF Reader LongBench Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Connect LCSlot retrieval output to a local Hugging Face `Qwen/Qwen3.5-4B` reader and add a LongBench v2 style before/after evaluation path.

**Architecture:** Keep the LCSlot retriever as the context selector and add a reader boundary that accepts either raw full context or LCSlot grouped context. The benchmark harness loads LongBench v2 examples, runs baseline full-context prompting and LCSlot retrieval prompting through the same reader, and reports accuracy plus Qwen official comparison metadata.

**Tech Stack:** PyTorch, Hugging Face Transformers, Hugging Face Datasets, Typer CLI, pytest.

---

### Task 1: Reader Prompt Boundary

**Files:**
- Create: `src/lcslot/reader.py`
- Test: `tests/test_reader.py`

- [x] **Step 1: Write failing tests**

Test that the LCSlot prompt renderer keeps duplicate chunks across retrieval groups, renders groups by existing order, and exposes a simple `generate` interface through an injectable backend.

- [x] **Step 2: Run tests to verify failure**

Run: `.\.venv\Scripts\python.exe -m pytest tests/test_reader.py -q -p no:cacheprovider`
Expected: import failure for `lcslot.reader`.

- [x] **Step 3: Implement minimal reader**

Add `ReaderRequest`, `ReaderResponse`, `PromptRenderer`, `HFLocalReader`, and `FakeReader`. `HFLocalReader` lazily imports Transformers so unit tests do not need a model download.

- [x] **Step 4: Run tests to verify pass**

Run the same test command and expect all reader tests to pass.

### Task 2: LongBench v2 Evaluation Harness

**Files:**
- Create: `src/lcslot/longbench.py`
- Test: `tests/test_longbench.py`

- [x] **Step 1: Write failing tests**

Test multiple-choice answer parsing, accuracy computation, official Qwen3.5-4B metadata, and baseline-vs-LCSlot evaluation with a fake reader.

- [x] **Step 2: Run tests to verify failure**

Run: `.\.venv\Scripts\python.exe -m pytest tests/test_longbench.py -q -p no:cacheprovider`
Expected: import failure for `lcslot.longbench`.

- [x] **Step 3: Implement minimal benchmark code**

Add LongBench example dataclass, dataset loader, chunker, evaluator, and report dataclasses. Keep official comparison as metadata instead of mixing it into local score.

- [x] **Step 4: Run tests to verify pass**

Run the same test command and expect all benchmark tests to pass.

### Task 3: CLI Integration

**Files:**
- Modify: `src/lcslot/cli.py`
- Test: `tests/test_cli.py`

- [x] **Step 1: Write failing CLI tests**

Test `reader-smoke` with fake reader and `longbench-eval --fake-reader` on fixture data.

- [x] **Step 2: Implement commands**

Add `reader-smoke` and `longbench-eval` commands. Default model id is `Qwen/Qwen3.5-4B`; tests use fake reader only.

- [x] **Step 3: Verify commands**

Run CLI tests and then the full test suite.

### Task 4: Documentation

**Files:**
- Modify: `README.md`

- [x] **Step 1: Document usage**

Add commands for fake smoke, real local Qwen smoke, LongBench sample eval, and official comparison interpretation.

- [x] **Step 2: Verify docs commands parse**

Run CLI help and inspect command output.
