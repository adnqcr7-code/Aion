"""
Aion v1 tokenizer setup. Per locked config: reuse Llama 2 tokenizer (32k
vocab), do not train a custom one for v1. This script sets it up and runs
the fertility check specified in the Phase 1 plan -- measures tokens/word
on a representative sample of the actual data mix (code + text + math), not
a generic sample.

Usage:
    python setup_tokenizer.py --sample_dir ../data --n_samples 200
"""

import argparse
import glob
import json
import os
import random


def load_tokenizer():
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained("meta-llama/Llama-2-7b-hf")
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    return tok


def measure_fertility(tokenizer, texts):
    """Returns average tokens-per-word across the given texts."""
    total_tokens = 0
    total_words = 0
    for text in texts:
        words = text.split()
        if not words:
            continue
        tokens = tokenizer.encode(text, add_special_tokens=False)
        total_tokens += len(tokens)
        total_words += len(words)
    if total_words == 0:
        return None
    return total_tokens / total_words


def sample_texts_by_category(data_dir, n_samples):
    """
    Pulls a sample from each subdirectory under data_dir, treating the
    directory structure as the category label (code/, general/, math/,
    docs/) -- matches the layout produced by the data pipeline.
    """
    categories = {}
    for category_dir in ["code", "general", "math", "docs"]:
        full_path = os.path.join(data_dir, category_dir)
        if not os.path.isdir(full_path):
            continue
        shard_files = glob.glob(os.path.join(full_path, "**", "*.jsonl"), recursive=True)
        texts = []
        for shard in shard_files:
            with open(shard, "r", encoding="utf-8") as f:
                for line in f:
                    try:
                        obj = json.loads(line)
                        t = obj.get("text", "")
                        if t.strip():
                            texts.append(t)
                    except json.JSONDecodeError:
                        continue
                    if len(texts) >= n_samples * 5:  # oversample then subsample, cheap
                        break
            if len(texts) >= n_samples * 5:
                break
        if texts:
            categories[category_dir] = random.sample(texts, min(n_samples, len(texts)))
    return categories


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sample_dir", type=str, default="../data")
    parser.add_argument("--n_samples", type=int, default=200)
    args = parser.parse_args()

    print("[tokenizer] loading Llama 2 tokenizer (32k vocab)")
    tokenizer = load_tokenizer()
    print(f"[tokenizer] loaded. vocab_size={tokenizer.vocab_size}")

    print(f"[tokenizer] sampling data from {args.sample_dir}")
    categories = sample_texts_by_category(args.sample_dir, args.n_samples)

    if not categories:
        print(f"[error] no data found under {args.sample_dir}/{{code,general,math,docs}}/. "
              f"Run the data pipeline first, then re-run this fertility check "
              f"before starting real training.")
        return

    print("\n--- Fertility report (tokens per word) ---")
    results = {}
    for category, texts in categories.items():
        fertility = measure_fertility(tokenizer, texts)
        results[category] = fertility
        print(f"  {category}: {fertility:.3f} tokens/word (n={len(texts)} samples)")

    code_fertility = results.get("code")
    print("\n--- Verdict ---")
    if code_fertility is not None and code_fertility > 1.5:
        print(f"[FLAG FOR HUMAN REVIEW] Code fertility ({code_fertility:.3f}) exceeds 1.5 "
              f"tokens/word threshold. Per project rules, this needs a human decision "
              f"before proceeding -- do not switch tokenizers automatically.")
    else:
        print(f"[OK] Fertility within acceptable range. Llama 2 tokenizer approved to proceed.")

    all_fertilities = [v for v in results.values() if v is not None]
    if all_fertilities:
        blended = sum(all_fertilities) / len(all_fertilities)
        print(f"\n(blended average across categories: {blended:.3f} -- reported for reference only, "
              f"the per-category numbers above are what matters per project rules)")


if __name__ == "__main__":
    main()
