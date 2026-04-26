# Latent Concept Slot Retrieval Transformer

This repository contains a PyTorch research-training implementation of a latent concept slot driven retrieval architecture.

The current implementation includes:

- trainable token embeddings, key/value encoders, slot update GRU, query generator, and Transformer reader;
- soft retrieval during training so gradients flow through the retriever;
- hard top-k retrieval for inference;
- sort groups by logical relevance and chunks within each group by time;
- preserve duplicate chunks across retrieval groups;
- answer, contrastive, budget, distillation, diversity, and sparse-assignment entropy losses;
- a research training engine with configurable optimizers, schedulers, checkpointing, resume, gradient accumulation, gradient clipping, AMP fallback, and TensorBoard logging.

Install dependencies:

```powershell
uv sync
```

Run tests:

```powershell
.\.venv\Scripts\python.exe -m pytest -q -p no:cacheprovider
```

Inspect resolved config:

```powershell
$env:PYTHONPATH = "src"
.\.venv\Scripts\python.exe -m lcslot.cli inspect-config
```

Run training:

```powershell
$env:PYTHONPATH = "src"
.\.venv\Scripts\python.exe -m lcslot.cli train --steps 20 --output-dir runs/default
```

Try a research optimizer:

```powershell
$env:PYTHONPATH = "src"
.\.venv\Scripts\python.exe -m lcslot.cli train --optimizer lion --steps 20 --output-dir runs/lion
```

Resume:

```powershell
$env:PYTHONPATH = "src"
.\.venv\Scripts\python.exe -m lcslot.cli train --steps 40 --output-dir runs/lion --resume-from runs/lion/checkpoint.pt
```

## Hugging Face Qwen Reader

The project can now connect LCSlot retrieval output to a local Hugging Face causal LM reader. The default real model is:

```text
Qwen/Qwen3.5-4B
```

Run a deterministic smoke test without downloading weights:

```powershell
$env:PYTHONPATH = "src"
.\.venv\Scripts\python.exe -m lcslot.cli reader-smoke --fake-reader --question "A or B?"
```

Run a real local Qwen smoke test:

```powershell
$env:PYTHONPATH = "src"
.\.venv\Scripts\python.exe -m lcslot.cli reader-smoke --model-id Qwen/Qwen3.5-4B --question "Return the letter A."
```

This loads the model through `transformers.AutoModelForCausalLM`. Expect the first run to download several GB of model weights.

## LongBench v2 Style Evaluation

The benchmark CLI reports:

- `question_only_accuracy`: Qwen reader before LCSlot context injection;
- `lcslot_accuracy`: Qwen reader after LCSlot retrieves grouped evidence;
- `full_context_accuracy`: optional raw full-context prompting, the mode closest to official LongBench evaluation.

Run the local fixture smoke test:

```powershell
$env:PYTHONPATH = "src"
.\.venv\Scripts\python.exe -m lcslot.cli longbench-eval --fixture tests/fixtures/longbench_min.jsonl --fake-reader --fake-answer-needle "hidden answer is B=B" --include-full-context
```

Run a small real LongBench v2 sample:

```powershell
$env:PYTHONPATH = "src"
.\.venv\Scripts\python.exe -m lcslot.cli longbench-eval --model-id Qwen/Qwen3.5-4B --limit 10 --include-full-context
```

The official `Qwen/Qwen3.5-4B` model card reports LongBench v2 score `50.0`. Local `lcslot_accuracy` is a compressed-context engineering metric and should not be treated as the same protocol unless you compare against the CLI's `full_context_accuracy`.
