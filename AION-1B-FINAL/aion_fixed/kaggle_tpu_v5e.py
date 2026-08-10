"""Minimal Kaggle TPU v5e launcher.

Run from the aion_fixed directory in a Kaggle TPU notebook:

    %env PJRT_DEVICE=TPU
    !python training/train.py --device tpu --config configs/aion_1b.yaml \
        --data /kaggle/input/aion-20b/data_20b \
        --checkpoint_dir /kaggle/working/aion_checkpoints \
        --micro_batch 1 --grad_accum 128

For a smoke test, add --max_steps 10.
"""
import os
import subprocess
import sys

os.environ.setdefault("PJRT_DEVICE", "TPU")
cmd = [sys.executable, "training/train.py", "--device", "tpu"] + sys.argv[1:]
raise SystemExit(subprocess.call(cmd))
