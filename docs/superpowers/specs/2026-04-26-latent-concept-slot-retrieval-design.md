# Latent Concept Slot Retrieval Transformer Design

## Goal

Build an executable PyTorch implementation for a Latent Concept Slot Retrieval Transformer training stack.

## Scope

This implementation covers:

- A concrete memory bank that stores original chunks, vector keys, vector values, timestamps, and metadata.
- A concept slot state that updates incrementally from incoming chunk embeddings.
- Slot-conditioned retrieval queries for a current question.
- Retrieval context assembly that groups by logical relevance and sorts within each group by time.
- No deduplication during retrieval assembly. A repeated chunk in multiple groups is preserved because its repeated appearance carries slot-level evidence.
- Training objective utilities for answer NLL, budget penalty, distillation KL, contrastive retrieval, slot diversity, and sparse-update entropy.
- A trainable PyTorch model with token embeddings, key/value encoders, GRU slot update, slot-conditioned query generator, soft retrieval, Transformer reader, and answer head.
- A small command-line training demo and unit tests.

This implementation trains a compact model on a deterministic toy batch. It is not a pretrained LLM, but it uses real PyTorch parameters, autograd, an optimizer loop, and differentiable retrieval during training.

## Architecture

The package is named `lcslot`.

- `torch_model.py` owns the primary trainable `LatentConceptSlotRetrievalModel`.
- `trainer.py` owns the toy optimizer loop and training report.
- `retrieval.py` owns hard top-k grouping behavior used by inference and tests.
- `memory.py`, `slots.py`, `vector.py`, `losses.py`, and `pipeline.py` remain lightweight reference utilities and compatibility helpers.
- `training_plan.py` describes the staged AI training strategy as structured data.
- `train.py` runs a deterministic PyTorch training demo.

## Retrieval Ordering Requirement

The retrieval builder returns a list of logical groups. Groups are ordered by logical relevance score, normally the best score produced by that slot query. Within each group, selected chunks are sorted by their original timestamp and insertion order.

The builder never deduplicates chunks. If chunk `x_3` is retrieved by slot 1 and slot 4, it appears in both groups. If a caller supplies repeated selected entries inside a group, those repetitions are preserved and sorted as separate evidence items.

## Handling Concept Drift

Long-context concept drift is treated as expected behavior, not as an exceptional failure. The slot update therefore exposes a retention gate. The system can preserve older slot state when a new chunk is weakly assigned, and it can also overwrite state when the stream legitimately changes topic.

## Testing Strategy

Tests use Python `pytest` and `unittest`:

- Memory preserves raw chunks and chronological metadata.
- Slot update assigns a chunk mostly to the best matching slot and keeps sparse assignment probabilities.
- Retrieval groups by slot relevance, sorts inside groups by time, and preserves duplicate chunks.
- Loss functions produce expected scalar values.
- The full pipeline observes history and builds a grouped context for a question.
- The PyTorch model produces answer logits, slot state, soft retrieved values, and gradients through real parameters.
- The toy training loop performs optimizer steps and reports parameter movement.

## Future Scaling

The next useful upgrade is to replace hash tokenization with a real tokenizer and dataset loader, then add Gumbel-TopK or straight-through hard retrieval fine-tuning after soft retrieval pretraining.
