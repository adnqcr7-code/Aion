"""Install/freeze AION's code-oriented tokenizer.

AION uses the public StarCoder2 tokenizer vocabulary (49,152 tokens), which was
built for code rather than the old Llama-2 tokenizer. The tokenizer already has
FIM markers. We do NOT add benchmark prompts, examples, or answer strings here.
"""
import argparse
from pathlib import Path
from transformers import AutoTokenizer

DEFAULT_SOURCE = "bigcode/starcoder2-3b"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default=DEFAULT_SOURCE)
    ap.add_argument("--output", default="../tokenizer/aion_tokenizer")
    args = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(args.source, use_fast=True)
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    tok.save_pretrained(out)

    required = ["<fim_prefix>", "<fim_suffix>", "<fim_middle>"]
    missing = [x for x in required if tok.convert_tokens_to_ids(x) == tok.unk_token_id]
    if missing:
        raise RuntimeError(f"Tokenizer is missing required FIM tokens: {missing}")

    print(f"saved tokenizer to {out}")
    print(f"vocab_size={len(tok)}")
    print(f"eos={tok.eos_token_id} pad={tok.pad_token_id}")
    for t in required:
        print(t, tok.convert_tokens_to_ids(t))


if __name__ == "__main__":
    main()
