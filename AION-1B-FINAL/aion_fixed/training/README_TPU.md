# Kaggle TPU v5e training

AION uses PyTorch/XLA's PJRT backend for TPU training. PyTorch/XLA documents
PJRT as the current TPU runtime and supports TPU devices through `torch_xla`.
Kaggle environments commonly provide the TPU/XLA stack already, so avoid
blindly reinstalling `torch`, `torch_xla`, or `libtpu` unless the notebook
requires it.

## 1. Select the Kaggle accelerator

Create a Kaggle notebook and select **TPU VM / TPU v5e** in the accelerator
settings. Confirm the runtime before training:

```python
import os
os.environ["PJRT_DEVICE"] = "TPU"
import torch_xla.core.xla_model as xm
print(xm.xla_device())
```

## 2. Smoke test first

```bash
python training/train.py \
  --device tpu \
  --config configs/aion_1b.yaml \
  --data /kaggle/input/aion-20b/data_20b \
  --checkpoint_dir /kaggle/working/aion_checkpoints \
  --micro_batch 1 \
  --grad_accum 2 \
  --max_steps 10
```

Do this before launching the 20B-token run. A 10-step test is cheap; discovering
on step 800,000 that a path is wrong is a remarkably expensive way to learn
file-system navigation.

## 3. Full run

The exact batch settings depend on the TPU memory and the sequence length. Start
with `micro_batch=1` and increase gradient accumulation until the desired global
token batch is reached without OOM/compile problems.

```bash
python training/train.py \
  --device tpu \
  --config configs/aion_1b.yaml \
  --data /kaggle/input/aion-20b/data_20b \
  --checkpoint_dir /kaggle/working/aion_checkpoints \
  --micro_batch 1 \
  --grad_accum 128
```

The trainer computes optimizer steps from:

`micro_batch × sequence_length × gradient_accumulation × TPU_replica_count`.

## 4. Resume

```bash
python training/train.py ... --device tpu --resume
```

Keep checkpoints in `/kaggle/working` and copy important checkpoints to a
persistent Kaggle Dataset/output location. Kaggle sessions are not immortal.

## 5. GPU fallback

The same trainer automatically falls back to CUDA when `--device auto` is used
and a CUDA GPU is available:

```bash
python training/train.py --device auto ...
```

Or force CUDA:

```bash
torchrun --nproc_per_node=1 training/train.py --device cuda ...
```

For multi-GPU CUDA training, use `torchrun --nproc_per_node=N` and the trainer's
DDP path.

## TPU-specific implementation notes

- TPU training uses `torch_xla` + PJRT.
- BF16 is used for TPU autocast.
- `xm.optimizer_step()` performs the XLA optimizer synchronization.
- The model uses fixed sequence shapes to reduce XLA recompilation.
- Checkpoints are written by the master ordinal only.
- No benchmark data is loaded by the trainer.
- AION remains a single decoder-only model. TPU support is only a training backend.
