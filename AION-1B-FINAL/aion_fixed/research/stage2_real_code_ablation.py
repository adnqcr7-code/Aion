"""
AION Stage 2: real-code ablation (50-150M scale).

Per docs/DECISION.md: the 1B baseline run starts now with aux_code_objectives
OFF. This script runs IN PARALLEL, cheaply, to test whether the three
objectives promoted by the synthetic pilot (research/test_invented_techniques.py)
actually transfer to real code -- not just generated toy programs.

Uses the REAL AION1B architecture (model/aion_model.py) at reduced scale, and
the REAL AST-derived labeler (research/code_objectives.py) -- not a toy stand-in.
This is the validation the design doc's Stage 2 calls for, run at a size that
finishes in hours on a single GPU/TPU, not days.

Promotion rule (same discipline as the pilot, now on real code):
  1. Each targeted held-out metric must improve >= 3 percentage points over baseline.
  2. LM loss regression must be <= 10% for any individual objective.
  3. Combined must also stay within the 10% LM regression limit.

Output: reports/stage2_real_code_results.json -- read this before deciding
whether to restart the 1B run with aux_code_objectives: true.

Usage:
    python stage2_real_code_ablation.py \
        --code_dir ../data/code/stack_v2 \
        --steps 2000 \
        --model_scale 100m \
        --out ../reports/stage2_real_code_results.json
"""

import argparse
import glob
import json
import random
import sys
import os
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import torch.nn.functional as F

from model.aion_model import AION1B, AIONConfig
from research.code_objectives import build_python_labels

SEED = 1729
random.seed(SEED)
torch.manual_seed(SEED)

MODEL_SCALES = {
    # (d_model, n_layers, n_heads, n_kv_heads, intermediate) -- same shape
    # family as the real 1B config, just smaller, so results are as
    # transferable as a scale-down experiment can be.
    "50m": (768, 8, 12, 4, 2048),
    "100m": (1024, 10, 16, 4, 2816),
    "150m": (1152, 12, 16, 4, 3072),
}


def load_python_files(code_dir, max_files=2000, max_chars=4000):
    """
    Loads real Python source from the project's data pipeline output
    (.jsonl shards with a "text" field) OR raw .py files if pointed at a
    plain directory -- supports both since Stage 2 might run before or
    after the full pipeline has produced shards.
    """
    texts = []

    jsonl_paths = glob.glob(os.path.join(code_dir, "**", "*.jsonl"), recursive=True)
    if jsonl_paths:
        for path in jsonl_paths:
            with open(path, "r", encoding="utf-8") as f:
                for line in f:
                    try:
                        obj = json.loads(line)
                        text = obj.get("text", "")
                    except json.JSONDecodeError:
                        continue
                    if text.strip().startswith(("import ", "from ", "def ", "class ", "#")) or "def " in text[:500]:
                        texts.append(text[:max_chars])
                    if len(texts) >= max_files:
                        break
            if len(texts) >= max_files:
                break
    else:
        py_paths = glob.glob(os.path.join(code_dir, "**", "*.py"), recursive=True)
        for p in py_paths[:max_files]:
            try:
                texts.append(Path(p).read_text(encoding="utf-8", errors="ignore")[:max_chars])
            except Exception:
                continue

    # Filter to only files that actually parse -- code_objectives.py requires
    # a valid AST, and Stage 2 should not silently skip failures, it should
    # report how many files were unusable (signal about corpus quality).
    valid = []
    parse_failures = 0
    for t in texts:
        try:
            build_python_labels(t)
            valid.append(t)
        except SyntaxError:
            parse_failures += 1
        except Exception:
            parse_failures += 1

    print(f"[data] loaded {len(texts)} candidate files, {len(valid)} parsed cleanly, {parse_failures} failed to parse")
    return valid


class RealCodeDataset:
    def __init__(self, texts, tokenizer, seq_len):
        self.examples = []
        for text in texts:
            try:
                labels = build_python_labels(text)
            except Exception:
                continue
            ids = tokenizer.encode(text)[:seq_len]
            if len(ids) < 8:
                continue
            state = (labels["state"] + [-100] * seq_len)[: len(ids)]
            entity = (labels["entity"] + [-100] * seq_len)[: len(ids)]
            hierarchy = (labels["hierarchy"] + [-100] * seq_len)[: len(ids)]
            self.examples.append(
                {"ids": ids, "state": state, "entity": entity, "hierarchy": hierarchy}
            )

    def sample_batch(self, batch_size, seq_len, device):
        exs = random.sample(self.examples, min(batch_size, len(self.examples)))
        pad = lambda arr, val: arr + [val] * (seq_len - len(arr))
        ids = torch.tensor([pad(e["ids"], 0)[:seq_len] for e in exs], dtype=torch.long, device=device)
        state = torch.tensor([pad(e["state"], -100)[:seq_len] for e in exs], dtype=torch.long, device=device)
        entity = torch.tensor([pad(e["entity"], -100)[:seq_len] for e in exs], dtype=torch.long, device=device)
        hierarchy = torch.tensor([pad(e["hierarchy"], -100)[:seq_len] for e in exs], dtype=torch.long, device=device)
        return ids, {"state": state, "entity": entity, "hierarchy": hierarchy}


def build_tokenizer():
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained("bigcode/starcoder2-15b")  # 49152-vocab family, matches locked config
    return tok


def accuracy(logits, targets):
    mask = targets != -100
    if mask.sum() == 0:
        return None
    preds = logits.argmax(-1)
    correct = (preds == targets) & mask
    return (correct.sum().float() / mask.sum().float()).item()


def train_variant(name, cfg_kwargs, dataset, val_dataset, steps, seq_len, batch_size, device):
    cfg = AIONConfig(**cfg_kwargs)
    model = AION1B(cfg).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, betas=(0.9, 0.95), weight_decay=0.1)

    weights = {"state": 0.20, "entity": 0.15, "hierarchy": 0.15}
    active = {
        "baseline": [],
        "dynamics": ["state"],
        "entity": ["entity"],
        "hierarchy": ["hierarchy"],
        "combined": ["state", "entity", "hierarchy"],
    }[name]

    for step in range(steps):
        ids, targets = dataset.sample_batch(batch_size, seq_len, device)
        code_targets = {k: targets[k] for k in active} if active else None
        out = model(ids, labels=ids, code_targets=code_targets)
        loss = out["loss"]
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if step % 100 == 0:
            print(f"  [{name}] step {step}/{steps} loss={loss.item():.4f}")

    model.eval()
    with torch.no_grad():
        val_ids, val_targets = val_dataset.sample_batch(min(64, len(val_dataset.examples)), seq_len, device)
        out = model(val_ids, labels=val_ids, code_targets=val_targets)
        # Recompute hidden states to evaluate the metric heads on validation data
        # (the model's forward() returns logits/loss but not raw hidden states).
        x = model.embed(val_ids)
        new_cache = None
        for layer in model.layers:
            x, _ = layer(x, model.rope, None, False)
        x = model.norm(x)
        metrics = {
            "lm": out["losses"]["lm"].item(),
            "state": accuracy(model.state_head(x), val_targets["state"]),
            "entity": accuracy(model.entity_head(x), val_targets["entity"]),
            "hierarchy": accuracy(model.hierarchy_head(x), val_targets["hierarchy"]),
        }
    return metrics


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--code_dir", type=str, required=True)
    parser.add_argument("--steps", type=int, default=2000)
    parser.add_argument("--model_scale", type=str, default="100m", choices=list(MODEL_SCALES.keys()))
    parser.add_argument("--seq_len", type=int, default=512)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--out", type=str, default="../reports/stage2_real_code_results.json")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cpu":
        print("[warning] running Stage 2 on CPU -- this is fine for a quick check but will be slow. "
              "Prefer running this on GPU/TPU alongside (not instead of) the 1B baseline run.")

    print("[setup] loading real Python code")
    texts = load_python_files(args.code_dir)
    if len(texts) < 50:
        print(f"[error] only found {len(texts)} usable Python files under {args.code_dir}. "
              f"Need real code data present before Stage 2 can run -- point --code_dir at "
              f"your code pipeline output, or a directory of real .py files.")
        return

    print("[setup] building tokenizer")
    tokenizer = build_tokenizer()

    random.shuffle(texts)
    split = int(len(texts) * 0.85)
    train_texts, val_texts = texts[:split], texts[split:]

    train_ds = RealCodeDataset(train_texts, tokenizer, args.seq_len)
    val_ds = RealCodeDataset(val_texts, tokenizer, args.seq_len)
    print(f"[setup] {len(train_ds.examples)} train examples, {len(val_ds.examples)} val examples")

    d, layers, heads, kv, inter = MODEL_SCALES[args.model_scale]
    base_cfg = dict(
        vocab_size=tokenizer.vocab_size,
        d_model=d, n_layers=layers, n_heads=heads, n_kv_heads=kv,
        intermediate_size=inter, max_seq_len=args.seq_len,
        aux_code_objectives=True,  # heads exist so all variants can be evaluated; only loss-mixing differs by variant
    )

    variants = ["baseline", "dynamics", "entity", "hierarchy", "combined"]
    results = {"device": device, "steps": args.steps, "model_scale": args.model_scale, "variants": {}}

    for v in variants:
        print(f"[stage2] training variant: {v}")
        results["variants"][v] = train_variant(v, base_cfg, train_ds, val_ds, args.steps, args.seq_len, args.batch_size, device)
        print(f"  -> {results['variants'][v]}")

    base = results["variants"]["baseline"]
    promote = []
    metric_map = {"dynamics": "state", "entity": "entity", "hierarchy": "hierarchy"}
    for v in ["dynamics", "entity", "hierarchy"]:
        metric = metric_map[v]
        if base[metric] is None or results["variants"][v][metric] is None:
            continue
        gain = results["variants"][v][metric] - base[metric]
        lm_reg = results["variants"][v]["lm"] / base["lm"] - 1
        if gain >= 0.03 and lm_reg <= 0.10:
            promote.append(v)

    combined = results["variants"]["combined"]
    combined_lm_reg = combined["lm"] / base["lm"] - 1
    results["promotion"] = {
        "promoted_on_real_code": promote,
        "combined_lm_regression": combined_lm_reg,
        "combined_passes": combined_lm_reg <= 0.10,
        "rule": "same as synthetic pilot: >=3pp gain on targeted metric AND <=10% LM regression",
        "recommendation": (
            "Enable aux_code_objectives: true and restart the 1B run"
            if len(promote) == 3 and combined_lm_reg <= 0.10
            else f"Only {promote} confirmed on real code -- do not blanket-enable all three; "
                 f"restart with only the confirmed objectives active, or keep aux off if none confirmed"
        ),
    }

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(results, indent=2))
    print(f"\n[done] results written to {args.out}")
    print(f"[done] promoted on real code: {promote}")
    print(f"[done] recommendation: {results['promotion']['recommendation']}")


if __name__ == "__main__":
    main()
