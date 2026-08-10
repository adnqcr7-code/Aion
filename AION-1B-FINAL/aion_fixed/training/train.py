"""AION-1B training launcher.

Hardware modes:
  auto  -> TPU/XLA when available, otherwise CUDA, otherwise CPU
  tpu   -> PyTorch/XLA PJRT (Kaggle TPU v5e friendly)
  cuda  -> CUDA / torchrun DDP
  cpu   -> CPU smoke testing

The model itself remains a single decoder-only LM. TPU support is only a
training backend; no agent/runtime is introduced.
"""
from __future__ import annotations

import argparse
import math
import os
import random
import time
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
import yaml

from model.aion_model import AIONConfig, AION1B

try:
    import torch_xla
    import torch_xla.core.xla_model as xm
    import torch_xla.runtime as xr
    import torch_xla.distributed.xla_multiprocessing as xmp
    HAS_XLA = True
except Exception:
    HAS_XLA = False
    torch_xla = xm = xr = xmp = None

try:
    from torch.nn.parallel import DistributedDataParallel as DDP
except Exception:
    DDP = None


def load_cfg(path: str):
    return yaml.safe_load(Path(path).read_text())


def build_model(cfg):
    m = cfg["model"]
    c = AIONConfig(
        vocab_size=m["vocab_size"], d_model=m["d_model"], n_layers=m["n_layers"],
        n_heads=m["n_heads"], n_kv_heads=m["n_kv_heads"],
        intermediate_size=m["intermediate_size"], max_seq_len=m["max_seq_len"],
        rope_theta=m["rope_theta"], norm_eps=m["norm_eps"], qk_norm=m["qk_norm"],
        attn_dropout=m.get("attn_dropout", 0.0),
        aux_code_objectives=m.get("aux_code_objectives", False),
        aux_weight_state=m.get("aux_weight_state", 0.0),
        aux_weight_entity=m.get("aux_weight_entity", 0.0),
        aux_weight_hierarchy=m.get("aux_weight_hierarchy", 0.0),
    )
    return AION1B(c)


class TokenStream:
    """Infinite fixed-shape token stream. Each worker uses a different seed."""
    def __init__(self, root, seq_len, mix, seed, rank=0):
        self.root = Path(root) / "train"
        self.seq_len = seq_len
        self.mix = mix
        self.rng = random.Random(seed + 100003 * rank)
        self.paths = {}
        for k in mix:
            paths = sorted((self.root / k).glob("*.bin"))
            if not paths:
                raise FileNotFoundError(f"No training shards for {k}: {self.root / k}")
            self.paths[k] = paths

    def _sample_category(self):
        cats = list(self.mix)
        return self.rng.choices(cats, weights=[self.mix[c] for c in cats], k=1)[0]

    def _chunks(self, path):
        arr = np.memmap(path, dtype=np.uint32, mode="r")
        usable = (len(arr) // self.seq_len) * self.seq_len
        if usable == 0:
            return
        start = self.rng.randrange(0, usable // self.seq_len) * self.seq_len
        for i in range(start, usable, self.seq_len):
            # Copy before handing to torch so the tensor is not backed by a memmap.
            yield torch.from_numpy(np.asarray(arr[i:i + self.seq_len], dtype=np.int64).copy())

    def __iter__(self):
        while True:
            cat = self._sample_category()
            path = self.rng.choice(self.paths[cat])
            yield from self._chunks(path)


class ValidationStream:
    def __init__(self, root, seq_len, max_batches=100, rank=0, world=1):
        self.samples = []
        root = Path(root) / "validation"
        all_samples = []
        if root.exists():
            for cat in sorted(root.iterdir()):
                for path in sorted(cat.glob("*.bin")):
                    arr = np.memmap(path, dtype=np.uint32, mode="r")
                    usable = (len(arr) // seq_len) * seq_len
                    for i in range(0, usable, seq_len):
                        all_samples.append(torch.from_numpy(np.asarray(arr[i:i+seq_len], dtype=np.int64).copy()))
                        if len(all_samples) >= max_batches * world:
                            break
                    if len(all_samples) >= max_batches * world:
                        break
                if len(all_samples) >= max_batches * world:
                    break
        self.samples = all_samples[rank::world][:max_batches]

    def __iter__(self):
        return iter(self.samples)


def choose_backend(requested: str):
    if requested == "tpu":
        if not HAS_XLA:
            raise RuntimeError("--device tpu requested, but torch_xla is not installed in this environment.")
        return "tpu"
    if requested == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("--device cuda requested, but CUDA is unavailable.")
        return "cuda"
    if requested == "cpu":
        return "cpu"
    # auto: prefer the Kaggle TPU/XLA runtime when it is present.
    if HAS_XLA and os.environ.get("PJRT_DEVICE", "").upper() == "TPU":
        return "tpu"
    if HAS_XLA:
        try:
            dev = str(xm.xla_device())
            if dev.startswith("xla") and "TPU" in os.environ.get("PJRT_DEVICE", "").upper():
                return "tpu"
        except Exception:
            pass
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def cosine_lr(step, warmup, total, peak, floor):
    if step < warmup:
        return peak * (step + 1) / max(1, warmup)
    p = min(1.0, (step - warmup) / max(1, total - warmup))
    return floor + 0.5 * (peak - floor) * (1.0 + math.cos(math.pi * p))


def add_checkpointing(model):
    if not model.training:
        return
    for layer in model.layers:
        old_forward = layer.forward
        def make_ckpt(fn):
            def wrapped(x, rope, past_kv=None, use_cache=False):
                if use_cache or past_kv is not None:
                    return fn(x, rope, past_kv, use_cache)
                def f(z):
                    y, _ = fn(z, rope, None, False)
                    return y
                y = torch.utils.checkpoint.checkpoint(f, x, use_reentrant=False)
                return y, None
            return wrapped
        layer.forward = make_ckpt(old_forward)


def optimizer_for(model, cfg):
    tc = cfg["training"]
    decay, no_decay = [], []
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if p.ndim >= 2 and "norm" not in n.lower():
            decay.append(p)
        else:
            no_decay.append(p)
    return torch.optim.AdamW(
        [{"params": decay, "weight_decay": tc["weight_decay"]},
         {"params": no_decay, "weight_decay": 0.0}],
        lr=tc["learning_rate"], betas=tuple(tc["betas"]), eps=tc["eps"])


def save_checkpoint(path, model, optimizer, step, tokens_seen, cfg, backend, scaler=None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = model.module if DDP is not None and isinstance(model, DDP) else model
    state = {
        "model": raw.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scaler": scaler.state_dict() if scaler is not None else None,
        "step": step,
        "tokens_seen": tokens_seen,
        "config": cfg,
        "backend": backend,
    }
    tmp = str(path) + ".tmp"
    if backend == "tpu":
        # Only the master ordinal writes the shared Kaggle filesystem. All replicas
        # already hold synchronized model/optimizer state after xm.optimizer_step.
        if xm.is_master_ordinal():
            xm.save(state, tmp)
            os.replace(tmp, path)
        xm.rendezvous("checkpoint_saved")
    else:
        torch.save(state, tmp)
        os.replace(tmp, path)


def load_checkpoint(path, model, optimizer, device, scaler=None):
    state = torch.load(path, map_location="cpu")
    model.load_state_dict(state["model"])
    optimizer.load_state_dict(state["optimizer"])
    if scaler is not None and state.get("scaler"):
        scaler.load_state_dict(state["scaler"])
    return int(state.get("step", 0)), int(state.get("tokens_seen", 0))


def train_worker(rank, flags):
    cfg = flags["cfg"]
    backend = flags["backend"]
    args = flags["args"]

    if backend == "tpu":
        # PJRT assigns each spawned worker an XLA device/ordinal.
        device = xm.xla_device()
        rank = int(xm.get_ordinal())
        world = int(xr.global_runtime_device_count())
        main_rank = xm.is_master_ordinal()
    elif backend == "cuda":
        ddp, rank, world, local = setup_cuda_dist()
        device = torch.device("cuda", local)
        main_rank = rank == 0
    else:
        rank, world, main_rank = 0, 1, True
        device = torch.device("cpu")

    seed = int(cfg["system"]["seed"]) + rank
    torch.manual_seed(seed); random.seed(seed); np.random.seed(seed)
    if backend == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = bool(cfg["precision"].get("allow_tf32", True))
        torch.backends.cudnn.allow_tf32 = bool(cfg["precision"].get("allow_tf32", True))

    model = build_model(cfg).to(device)
    if cfg["training"].get("gradient_checkpointing", True):
        add_checkpointing(model)

    if main_rank:
        print(f"backend={backend} world={world} device={device}")
        print(f"AION parameters: {model.count_params():,} ({model.count_params()/1e9:.3f}B)")

    ddp = False
    if backend == "cuda":
        ddp, _, _, _ = setup_cuda_dist(already_initialized=True)
        if ddp:
            model = DDP(model, device_ids=[device.index], broadcast_buffers=False, find_unused_parameters=False)

    raw_model = model.module if DDP is not None and isinstance(model, DDP) else model
    opt = optimizer_for(raw_model, cfg)

    use_bf16 = backend in {"tpu", "cuda"}
    scaler = None
    if backend == "cuda" and not torch.cuda.is_bf16_supported():
        scaler = torch.cuda.amp.GradScaler(enabled=True)
        use_bf16 = False

    ckpt_dir = Path(args["checkpoint_dir"]); ckpt_dir.mkdir(parents=True, exist_ok=True)
    ckpt = ckpt_dir / "aion_1b_latest.pt"
    start_step = 0; tokens_seen = 0
    if args["resume"] and ckpt.exists():
        start_step, tokens_seen = load_checkpoint(ckpt, raw_model, opt, device, scaler)
        if main_rank:
            print(f"resumed step={start_step} tokens={tokens_seen/1e9:.3f}B")

    seq_len = int(cfg["model"]["max_seq_len"])
    stream = iter(TokenStream(args["data"], seq_len, cfg["data"]["mix"], seed, rank))
    val = list(ValidationStream(args["data"], seq_len, cfg["training"]["max_eval_batches"], rank, world))

    micro_batch = args["micro_batch"]
    grad_accum = args["grad_accum"]
    # Each TPU worker owns one replica. Global tokens include all replicas.
    tokens_per_step = micro_batch * seq_len * grad_accum * world
    total_steps = args["max_steps"] or math.ceil(cfg["training"]["total_tokens"] / tokens_per_step)
    warmup = max(1, math.ceil(cfg["training"]["warmup_tokens"] / tokens_per_step))

    if main_rank:
        print(f"micro_batch={micro_batch} grad_accum={grad_accum} global_tokens/step={tokens_per_step:,}")
        print(f"total_steps={total_steps:,} warmup_steps={warmup:,}")

    model.train(); t0 = time.time(); step = start_step
    while step < total_steps:
        opt.zero_grad(set_to_none=True)
        loss_acc = 0.0
        for _ in range(grad_accum):
            batch = torch.stack([next(stream) for _ in range(micro_batch)]).to(device)
            if backend == "cuda":
                dtype = torch.bfloat16 if use_bf16 else torch.float16
                with torch.autocast(device_type="cuda", dtype=dtype, enabled=True):
                    out = model(batch, labels=batch)
                    loss = out["loss"] / grad_accum
            elif backend == "tpu":
                with torch.autocast(device_type="xla", dtype=torch.bfloat16, enabled=True):
                    out = model(batch, labels=batch)
                    loss = out["loss"] / grad_accum
            else:
                out = model(batch, labels=batch)
                loss = out["loss"] / grad_accum
            if not torch.isfinite(loss):
                raise FloatingPointError(f"non-finite loss at step {step}")
            if scaler is not None:
                scaler.scale(loss).backward()
            else:
                loss.backward()
            loss_acc += float(loss.detach().cpu())

        if scaler is not None:
            scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(raw_model.parameters(), cfg["training"]["gradient_clip_norm"])

        if backend == "tpu":
            xm.optimizer_step(opt, barrier=True)
            xm.mark_step()
        elif scaler is not None:
            scaler.step(opt); scaler.update()
        else:
            opt.step()

        lr = cosine_lr(step, warmup, total_steps, cfg["training"]["learning_rate"], cfg["training"]["min_learning_rate"])
        for g in opt.param_groups: g["lr"] = lr
        step += 1; tokens_seen += tokens_per_step

        if main_rank and step % cfg["training"]["log_every"] == 0:
            elapsed = max(1e-6, time.time() - t0)
            tok_s = (step - start_step) * tokens_per_step / elapsed
            print(f"step={step}/{total_steps} loss={loss_acc:.5f} lr={lr:.3e} tokens={tokens_seen/1e9:.3f}B tok/s={tok_s:,.0f}", flush=True)

        if val and step % cfg["training"]["eval_every"] == 0:
            raw_model.eval(); local_sum = 0.0; local_n = 0
            with torch.no_grad():
                for vb in val:
                    vb = vb.unsqueeze(0).to(device)
                    if backend == "cuda":
                        with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_bf16):
                            vl = raw_model(vb, labels=vb)["loss"]
                    elif backend == "tpu":
                        with torch.autocast(device_type="xla", dtype=torch.bfloat16, enabled=True):
                            vl = raw_model(vb, labels=vb)["loss"]
                    else:
                        vl = raw_model(vb, labels=vb)["loss"]
                    local_sum += float(vl.detach().cpu()); local_n += 1
            if backend == "tpu":
                totals = torch.tensor([local_sum, local_n], device=device, dtype=torch.float32)
                totals = xm.all_reduce(xm.REDUCE_SUM, totals, scale=1.0)
                total = float(totals[0].cpu()); nval = int(totals[1].cpu())
            elif ddp:
                totals = torch.tensor([local_sum, local_n], device=device, dtype=torch.float32)
                dist.all_reduce(totals, op=dist.ReduceOp.SUM)
                total = float(totals[0].cpu()); nval = int(totals[1].cpu())
            else:
                total, nval = local_sum, local_n
            if main_rank:
                print(f"EVAL step={step} loss={total/max(1,nval):.5f}", flush=True)
            raw_model.train()

        if main_rank and step % cfg["training"]["checkpoint_every"] == 0:
            save_checkpoint(ckpt, model, opt, step, tokens_seen, cfg, backend, scaler)
            save_checkpoint(ckpt_dir / f"aion_1b_step_{step:07d}.pt", model, opt, step, tokens_seen, cfg, backend, scaler)

    if main_rank:
        save_checkpoint(ckpt, model, opt, step, tokens_seen, cfg, backend, scaler)
        print("training complete", flush=True)
    if backend == "cuda" and ddp:
        dist.destroy_process_group()


def setup_cuda_dist(already_initialized=False):
    if already_initialized:
        if dist.is_initialized():
            return True, dist.get_rank(), dist.get_world_size(), int(os.environ.get("LOCAL_RANK", 0))
        return False, 0, 1, 0
    if "RANK" in os.environ and "WORLD_SIZE" in os.environ:
        rank = int(os.environ["RANK"]); world = int(os.environ["WORLD_SIZE"]); local = int(os.environ.get("LOCAL_RANK", 0))
        dist.init_process_group("nccl")
        torch.cuda.set_device(local)
        return True, rank, world, local
    return False, 0, 1, 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="../configs/aion_1b.yaml")
    ap.add_argument("--data", default="../data_20b")
    ap.add_argument("--checkpoint_dir", default="../checkpoints")
    ap.add_argument("--micro_batch", type=int, default=1)
    ap.add_argument("--grad_accum", type=int, default=128)
    ap.add_argument("--max_steps", type=int, default=None)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--device", choices=["auto", "tpu", "cuda", "cpu"], default="auto")
    args = vars(ap.parse_args())
    cfg = load_cfg(args["config"])
    backend = choose_backend(args["device"])
    flags = {"cfg": cfg, "backend": backend, "args": args}

    if backend == "tpu":
        # PJRT handles TPU process creation. Kaggle TPU v5e environments expose
        # the TPU through PJRT; xmp.spawn creates one worker per visible device.
        xmp.spawn(train_worker, args=(flags,), start_method="fork")
    else:
        train_worker(0, flags)


if __name__ == "__main__":
    main()
