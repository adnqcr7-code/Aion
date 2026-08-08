# Aion

A 1B parameter language model, trained from scratch by one person on free-tier TPU/GPU — built for coding, no shortcuts on the data.

No pretrained checkpoints. No fine-tuning someone else's base model. Every weight in Aion starts from random initialization and learns from a data pipeline built for this project — sourced, deduplicated, and mixed by hand, then trained on Kaggle's free TPU v5e-8 and T4 x2 GPU quotas.

This repo documents the build in the open: the plan, the research behind every major decision, the pipeline code, and the training run itself.

---

## What Aion is

- **Architecture:** TinyLlama-style decoder-only transformer — RoPE, RMSNorm, SwiGLU, grouped query attention
- **Scale:** ~1B parameters
- **Focus:** coding ability first, general chat as a secondary capability added after the base model exists
- **Data:** ~20B tokens (~32-48GB), code-heavy mix — StarCoderData, SlimPajama, math/reasoning data
- **Compute:** Kaggle free tier — TPU v5e-8 (~20hr/week) and T4 x2 GPU (~30hr/week), no paid cluster
- **Timeline:** 30 day target, 37 day hard cap

## What Aion is not

- Not a fine-tune of an existing model
- Not aiming to beat frontier or even mid-size open models — the goal is a real, working small coding model built end-to-end by one person, on free compute, with a documented and defensible process
- Not skipping validation to move fast — every stage is gated on review before scaling up

## Project structure

```
aion/
├── data_pipeline/       # downloader + crawler + dedup (resume-safe, no duplicate files)
├── tokenizer/           # tokenizer setup + fertility checks
├── training/            # model definition, training loop, configs
├── checkpoints/         # (gitignored) local checkpoint cache
├── docs/
│   ├── plan.md          # phased build plan
│   └── research/        # the research reports each major decision is based on
└── configs/
    └── aion_v1.yaml      # locked hyperparameters and architecture config
```

## Build plan

See [`docs/plan.md`](docs/plan.md) for the full phased plan. Short version: build the pipeline, validate it on a small slice before touching real compute budget, then scale to the full run — with a manual review gate between every phase.

## Status

🚧 In progress. Phase 1 (pipeline build) — see `docs/plan.md` for current phase.

## Why this exists

Most "build an LLM from scratch" writeups stop at toy scale or skip the parts that are actually hard — data curation, dedup, and getting a stable training run on constrained hardware. This project does all of it, on hardware anyone can access for free, and documents the real decisions (including the wrong turns) along the way.
