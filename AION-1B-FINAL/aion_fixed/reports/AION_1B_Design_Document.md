# AION-1B Design Document

## Purpose

AION is a single compact language model designed for programming. It should work as a normal text-in/text-out model and should be straightforward to distribute through Ollama.

The model is not an agent. External tools, memory, and runtimes are optional future integrations and are not part of the core research contribution.

## Core architecture

- Decoder-only Transformer
- Grouped-query attention
- QK normalization
- RMSNorm
- SwiGLU feed-forward layers
- RoPE positional encoding
- tied input/output embeddings
- 8K initial context target
- code-heavy 20B-token pretraining corpus
- FIM on a controlled portion of code

## New AION training idea

AION adds three code-native auxiliary objectives that survived a controlled pilot:

1. **Program Dynamics:** learn a coarse state/phase representation of the program as statements progress.
2. **Semantic Entity Tracking:** preserve identity of the same variable/function/class across its references.
3. **Hierarchical Program Representation:** preserve AST-derived structural depth.

These objectives are training-only. They shape the hidden representation but do not require additional components during inference.

## Model interface

Normal inference remains:

```text
prompt tokens
     |
     v
 AION Transformer
     |
     v
next-token distribution
```

During training, labeled code examples may additionally provide:

```text
hidden states
  |       |        |
  v       v        v
state   entity   hierarchy
head     head      head
```

The auxiliary losses are masked and weighted so that ordinary language modeling remains the dominant objective.

## Data policy

AION's training pipeline must not intentionally include benchmark questions, benchmark answer keys, or benchmark-specific solution collections.

A separate benchmark corpus may be supplied only as an exclusion list to the contamination filter.

Training and validation are separated by document hash before packing.

## Development path

### Stage 1: research pilot

Use tiny models and generated programs to reject bad objectives cheaply.

### Stage 2: 50M-150M real-code ablation

Train:

- baseline
- dynamics only
- entity only
- hierarchy only
- promoted combination

Use held-out repositories and language-specific structural tests.

### Stage 3: 1B architecture freeze

Only after the ablation is stable should the final AION-1B architecture be frozen.

### Stage 4: 20B-token pretraining

Build the decontaminated, deduplicated corpus and train the frozen architecture.

### Stage 5: post-training

Instruction tuning, FIM specialization, code repair, explanation, and transformation data should remain separate from the base pretraining corpus and should also be checked for evaluation contamination.

## What AION is trying to be

AION is not trying to win by being the largest model in the room. The project is testing whether a small model can become unusually good at programming by learning representations that are closer to the structure and dynamics of programs.
