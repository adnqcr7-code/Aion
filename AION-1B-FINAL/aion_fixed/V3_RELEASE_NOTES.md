# AION-1B v3 Release Notes

## What changed

AION-1B v3 keeps the model as a single decoder-only language model and adds a real hardware backend layer.

### Primary training target
- Kaggle TPU v5e
- PyTorch/XLA
- PJRT runtime
- BF16 autocast
- XLA-synchronized optimizer steps
- per-replica token streams
- master-only shared-filesystem checkpointing

### GPU fallback
- CUDA support remains in the same launcher
- CUDA DDP works through `torchrun`
- `--device auto` selects TPU PJRT first when a TPU environment is detected, then CUDA, then CPU

### CPU
- CPU remains available for architecture and pipeline smoke tests. It is not a realistic 20B-token training backend.

## Important honesty about the research objectives

The three promoted code-native objectives remain implemented as optional training-only heads in the model. The current 20B token binary corpus format stores token IDs only, so the default full pretraining launcher does not silently fabricate labels for those heads. This is intentional. The objectives should only be enabled in a training run whose dataset shards contain validated token-aligned labels.

The research screening that promoted the objectives therefore remains separate from the clean language-model pretraining path. This prevents an attractive research feature from becoming fake supervision.

## Validation performed for this release

- Python compilation checks passed for model, trainer, data builder, audit tool, and hardware checker.
- CPU tiny-model forward/loss test passed.
- CPU one-step trainer smoke test passed.
- TPU code path is written for PyTorch/XLA PJRT but cannot be executed in this non-TPU environment. The first Kaggle run must therefore be a short `--max_steps 10` smoke test.

## Benchmark contamination

No benchmark questions or benchmark answer keys are introduced by the TPU backend or trainer. The training corpus builder keeps benchmark material in an exclusion-only path. Evaluation data must remain outside the training corpus.
