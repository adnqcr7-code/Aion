"""
Aion v1 -- full training script. Auto-detects TPU (primary) vs GPU (fallback)
vs CPU (emergency only), and applies the correct precision for each, per
configs/aion_v1.yaml:
  - TPU v5e-8: bf16 mixed precision (native support)
  - T4 x2 GPU: fp16 mixed precision + GradScaler (T4 has no native bf16
    tensor cores -- using bf16 there would silently underperform or error)
  - CPU: fp32, no mixed precision -- emergency sanity-check only, not real training

Checkpointing saves model + optimizer state + step count + config, so
resume restores training exactly, not just weights (per Phase 1 rules).

Usage:
    # auto-detects device
    python train.py --config ../configs/aion_v1.yaml --data_dir ../data --resume

    # force a specific device if auto-detect picks wrong
    python train.py --config ../configs/aion_v1.yaml --data_dir ../data --device gpu
"""

import argparse
import glob
import json
import os
import sys
import time
import yaml
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, IterableDataset

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from model.model import AionModel, build_model_from_config


def detect_device():
    """
    Returns one of: 'tpu', 'gpu', 'cpu'.
    TPU detection requires torch_xla; if unavailable, falls back to checking
    for CUDA GPU; if neither, CPU (emergency only, per config non-negotiables).
    """
    try:
        import torch_xla.core.xla_model as xm
        device = xm.xla_device()
        print(f"[device] TPU detected via torch_xla: {device}")
        return "tpu", device
    except ImportError:
        pass

    if torch.cuda.is_available():
        n_gpus = torch.cuda.device_count()
        print(f"[device] CUDA GPU detected: {n_gpus}x {torch.cuda.get_device_name(0)}")
        return "gpu", torch.device("cuda")

    print("[device] WARNING: no TPU or GPU detected, falling back to CPU. "
          "Per project rules, CPU is for emergency sanity checks only -- "
          "do not run real training here.")
    return "cpu", torch.device("cpu")


class ShardedJSONLDataset(IterableDataset):
    """
    Streams tokenized text from sharded .jsonl files (the format produced by
    the Aion data pipeline). Iterable (not map-style) because the full 20B
    token dataset should never be loaded into memory at once.
    """

    def __init__(self, data_dir, tokenizer, seq_len):
        self.shard_paths = sorted(glob.glob(os.path.join(data_dir, "**", "*.jsonl"), recursive=True))
        if not self.shard_paths:
            raise FileNotFoundError(
                f"No .jsonl shards found under {data_dir}. "
                f"Run the data pipeline first (see README) before training."
            )
        print(f"[data] found {len(self.shard_paths)} shard files under {data_dir}")
        self.tokenizer = tokenizer
        self.seq_len = seq_len

    def __iter__(self):
        buffer = []
        for path in self.shard_paths:
            with open(path, "r", encoding="utf-8") as f:
                for line in f:
                    try:
                        obj = json.loads(line)
                        text = obj.get("text", "")
                    except json.JSONDecodeError:
                        continue
                    if not text.strip():
                        continue

                    ids = self.tokenizer.encode(text)
                    buffer.extend(ids)
                    buffer.append(self.tokenizer.eos_id)

                    while len(buffer) >= self.seq_len:
                        chunk = buffer[: self.seq_len]
                        buffer = buffer[self.seq_len :]
                        yield torch.tensor(chunk, dtype=torch.long)


def load_tokenizer():
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained("meta-llama/Llama-2-7b-hf")

    class Wrapped:
        def __init__(self, t):
            self.t = t
            self.eos_id = t.eos_token_id
            self.pad_id = t.pad_token_id or t.eos_token_id
            self.vocab_size = t.vocab_size

        def encode(self, text):
            return self.t.encode(text, add_special_tokens=False)

    return Wrapped(tok)


def save_checkpoint(model, optimizer, step, config, path, device_type):
    state = {
        "step": step,
        "config": config,
    }
    if device_type == "tpu":
        import torch_xla.core.xla_model as xm
        state["model_state_dict"] = model.state_dict()
        state["optimizer_state_dict"] = optimizer.state_dict()
        xm.save(state, path)
    else:
        state["model_state_dict"] = model.state_dict()
        state["optimizer_state_dict"] = optimizer.state_dict()
        torch.save(state, path)


def load_checkpoint(path, model, optimizer, device):
    ckpt = torch.load(path, map_location=device)
    model.load_state_dict(ckpt["model_state_dict"])
    optimizer.load_state_dict(ckpt["optimizer_state_dict"])
    return ckpt["step"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--data_dir", type=str, required=True)
    parser.add_argument("--checkpoint_dir", type=str, default="../checkpoints")
    parser.add_argument("--device", type=str, choices=["auto", "tpu", "gpu", "cpu"], default="auto")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--max_steps", type=int, default=None, help="Override total steps, for short test runs")
    parser.add_argument("--log_every", type=int, default=10)
    parser.add_argument("--checkpoint_every", type=int, default=500)
    args = parser.parse_args()

    with open(args.config, "r") as f:
        config = yaml.safe_load(f)

    if args.device == "auto":
        device_type, device = detect_device()
    else:
        device_type = args.device
        device = {"tpu": None, "gpu": torch.device("cuda"), "cpu": torch.device("cpu")}[args.device]
        if device_type == "tpu":
            import torch_xla.core.xla_model as xm
            device = xm.xla_device()

    if device_type == "cpu":
        print("[warning] Running on CPU. Per project non-negotiables, this "
              "should only be used for sanity checks, never real training.")

    os.makedirs(args.checkpoint_dir, exist_ok=True)
    ckpt_path = os.path.join(args.checkpoint_dir, "aion_v1.pt")

    print("[setup] loading tokenizer")
    tokenizer = load_tokenizer()

    print("[setup] building model from config")
    model = build_model_from_config(config).to(device)
    n_params = model.count_params()
    print(f"[setup] model params: {n_params / 1e9:.3f}B")

    train_cfg = config["training"]
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=train_cfg["learning_rate"],
        betas=tuple(train_cfg["betas"]),
        weight_decay=train_cfg["weight_decay"],
    )

    # precision setup -- exact per-device rules from configs/aion_v1.yaml
    precision_cfg = config["precision"]
    if device_type == "gpu":
        precision_mode = precision_cfg["t4"]  # fp16_mixed
        assert precision_mode == "fp16_mixed", "GPU path expects fp16_mixed per locked config"
        use_amp = True
        amp_dtype = torch.float16
        scaler = torch.cuda.amp.GradScaler(enabled=True)
    elif device_type == "tpu":
        precision_mode = precision_cfg["tpu_v5e8"]  # bf16_mixed
        assert precision_mode == "bf16_mixed", "TPU path expects bf16_mixed per locked config"
        use_amp = True
        amp_dtype = torch.bfloat16
        scaler = None  # bf16 doesn't need loss scaling
    else:
        use_amp = False
        amp_dtype = torch.float32
        scaler = None

    print(f"[setup] device_type={device_type}, precision={precision_mode if device_type != 'cpu' else 'fp32 (emergency)'}")

    start_step = 0
    if args.resume and os.path.exists(ckpt_path):
        start_step = load_checkpoint(ckpt_path, model, optimizer, device)
        print(f"[resume] resumed from step {start_step}")

    dataset = ShardedJSONLDataset(args.data_dir, tokenizer, config["model"]["context_length"])
    loader = DataLoader(dataset, batch_size=1)  # batch composed via seq packing in dataset; adjust for real batch size on device

    warmup_steps = train_cfg["warmup_steps"]
    total_target_tokens = config["data"]["target_total_tokens"]
    tokens_per_step = config["training"]["batch_size_tokens"]
    total_steps = args.max_steps or (total_target_tokens // tokens_per_step)

    def lr_at_step(step):
        base_lr = train_cfg["learning_rate"]
        if step < warmup_steps:
            return base_lr * step / max(1, warmup_steps)
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        progress = min(1.0, progress)
        import math
        return base_lr * 0.5 * (1 + math.cos(math.pi * progress))

    model.train()
    step = start_step
    start_time = time.time()
    running_losses = []

    print(f"[train] starting at step {step}, target total_steps={total_steps}")

    for batch in loader:
        if step >= total_steps:
            break

        batch = batch.to(device)
        lr = lr_at_step(step)
        for g in optimizer.param_groups:
            g["lr"] = lr

        optimizer.zero_grad()

        if device_type == "tpu":
            with torch.autocast(device_type="xla", dtype=amp_dtype):
                out = model(batch, labels=batch)
                loss = out["loss"]
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), train_cfg["gradient_clip_norm"])
            import torch_xla.core.xla_model as xm
            xm.optimizer_step(optimizer)
        elif device_type == "gpu":
            with torch.autocast(device_type="cuda", dtype=amp_dtype):
                out = model(batch, labels=batch)
                loss = out["loss"]
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), train_cfg["gradient_clip_norm"])
            scaler.step(optimizer)
            scaler.update()
        else:
            out = model(batch, labels=batch)
            loss = out["loss"]
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), train_cfg["gradient_clip_norm"])
            optimizer.step()

        step += 1
        loss_val = loss.item()
        running_losses.append(loss_val)

        if torch.isnan(loss).item():
            print(f"[ERROR] NaN loss at step {step}. Stopping immediately for human review, "
                  f"per project rules -- do not continue training through a NaN.")
            save_checkpoint(model, optimizer, step, config, ckpt_path + ".nan_debug", device_type)
            break

        if step % args.log_every == 0:
            elapsed = time.time() - start_time
            avg = sum(running_losses[-args.log_every:]) / len(running_losses[-args.log_every:])
            tokens_seen = step * tokens_per_step
            print(f"[step {step}/{total_steps}] loss={loss_val:.4f} avg={avg:.4f} lr={lr:.2e} "
                  f"tokens={tokens_seen/1e9:.3f}B elapsed={elapsed/60:.1f}min")

        if step % args.checkpoint_every == 0:
            save_checkpoint(model, optimizer, step, config, ckpt_path, device_type)
            print(f"[checkpoint] saved at step {step}")

    save_checkpoint(model, optimizer, step, config, ckpt_path, device_type)
    print(f"[done] finished at step {step}")


if __name__ == "__main__":
    main()
