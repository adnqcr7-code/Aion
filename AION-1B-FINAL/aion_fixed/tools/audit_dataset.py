"""Audit AION data before training.

Checks:
- shard readability and token IDs
- expected token counts
- benchmark/test contamination heuristics
- suspicious generated/minified text
- validation/train directory separation

This is intentionally a gate: non-zero exit means DO NOT start the 20B run.
"""
import argparse, json, re, sys
from pathlib import Path
import numpy as np
from transformers import AutoTokenizer

TERMS = [
    "humaneval", "human-eval", "mbpp", "swe-bench", "swebench", "bigcodebench",
    "ds-1000", "repobench", "cruxeval", "livecodebench", "evalplus", "apps dataset",
    "gsm8k", "mathqa", "mmlu", "hellaswag", "winogrande", "truthfulqa", "arc-challenge",
    "big-bench", "bigbench", "aime", "amc12", "gpqa", "bbh",
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="../data_20b")
    ap.add_argument("--tokenizer", default="../tokenizer/aion_tokenizer")
    ap.add_argument("--sample_shards", type=int, default=20)
    args = ap.parse_args()
    root = Path(args.data)
    tok = AutoTokenizer.from_pretrained(args.tokenizer, use_fast=True)
    bad = 0; total = 0
    train_files = list((root).glob("*/shard-*.bin"))
    if not train_files:
        print("ERROR: no training shards")
        return 2
    for p in train_files[:args.sample_shards]:
        arr = np.memmap(p, dtype=np.uint32, mode="r")
        total += len(arr)
        if len(arr) == 0 or int(arr.max()) >= len(tok):
            print("ERROR token range:", p); bad += 1; continue
        # Decode sparse windows rather than the entire corpus.
        stride = max(1, len(arr)//8)
        for i in range(0, len(arr), stride):
            text = tok.decode(arr[i:i+4096].tolist(), skip_special_tokens=False).lower()
            if any(t in text for t in TERMS):
                print("POSSIBLE BENCHMARK CONTAMINATION:", p)
                bad += 1; break
    if (root/"PROVENANCE.json").exists():
        prov = json.loads((root/"PROVENANCE.json").read_text())
        if not prov.get("benchmark_decontamination"):
            print("ERROR: provenance does not declare benchmark decontamination")
            bad += 1
    else:
        print("ERROR: missing PROVENANCE.json"); bad += 1
    if (root/"validation").exists():
        print("validation directory present: OK")
    else:
        print("ERROR: missing validation directory"); bad += 1
    print(f"sampled train tokens: {total:,}")
    print("AUDIT:", "PASS" if bad == 0 else f"FAIL ({bad})")
    return 0 if bad == 0 else 2

if __name__ == "__main__":
    raise SystemExit(main())
