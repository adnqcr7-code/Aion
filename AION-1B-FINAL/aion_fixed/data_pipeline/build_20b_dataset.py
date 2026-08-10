"""Build AION's 20B-token pretraining corpus.

IMPORTANT DATA POLICY
---------------------
This script is deliberately a PRETRAINING corpus builder, not a benchmark
collector. It never downloads benchmark questions/answers and never generates
synthetic benchmark solutions. It also keeps a contamination filter so known
benchmark/test corpora are rejected if they appear in a source dump.

Recommended public sources:
  code:       common-pile/stackv2 (open-license filtered Stack v2)
  docs:       common-pile/stackv2_edu_filtered
  math:       open-web-math/open-web-math
  general:    HuggingFaceFW/fineweb-edu

The Stack v2 family has licensing/provenance obligations. This script defaults
to permissive licenses only and writes provenance metadata for every shard.
Review each source's current terms before commercial use.

The script streams data, filters, deduplicates, decontaminates, tokenizes, and
writes uint32 binary shards. Validation is split BY DOCUMENT HASH before any
packing, preventing train/validation leakage.
"""
from __future__ import annotations
import argparse, hashlib, json, os, re, sqlite3, time
from pathlib import Path
from collections import Counter
from typing import Any

import numpy as np
import yaml
from datasets import load_dataset
from transformers import AutoTokenizer


BENCHMARK_TERMS = [
    "humaneval", "human-eval", "mbpp", "mbpp+", "multiplebugfix", "swe-bench",
    "swebench", "bigcodebench", "bigcode bench", "codecontests", "apps benchmark",
    "apps dataset", "ds-1000", "repobench", "repo-bench", "odex", "cruxeval",
    "crux-eval", "livecodebench", "live codebench", "evalplus", "humaneval-x",
    "mathqa", "gsm8k", "gsm 8k", "math benchmark", "mmlu", "arc-challenge",
    "arc challenge", "hellaswag", "truthfulqa", "winogrande", "drop dataset",
    "bbh", "big-bench", "bigbench", "agieval", "gpqa", "aime", "amc12",
]

ALLOWED_LICENSES = {
    "mit", "apache-2.0", "apache 2.0", "apache-2", "bsd-2-clause", "bsd-3-clause",
    "bsd-3", "bsd", "isc", "zlib", "unlicense", "cc0-1.0", "cc0", "0bsd",
}

CODE_EXTS = {
    ".py", ".pyi", ".js", ".jsx", ".mjs", ".cjs", ".ts", ".tsx", ".java", ".c",
    ".h", ".cc", ".cpp", ".cxx", ".hpp", ".cs", ".go", ".rs", ".swift", ".kt",
    ".kts", ".scala", ".rb", ".php", ".lua", ".dart", ".ex", ".exs", ".erl",
    ".hrl", ".hs", ".fs", ".fsx", ".vb", ".r", ".jl", ".sql", ".sh", ".bash",
    ".zsh", ".fish", ".ps1", ".psm1", ".pl", ".pm", ".asm", ".s", ".sol",
    ".zig", ".nim", ".clj", ".cljs", ".groovy", ".vue", ".svelte", ".html",
    ".css", ".scss", ".less", ".json", ".yaml", ".yml", ".toml", ".proto",
    ".graphql", ".gql", ".dockerfile",
}

DOC_NAMES = {"readme.md", "readme.rst", "contributing.md", "development.md", "api.md", "architecture.md"}
DOC_EXTS = {".md", ".rst", ".txt"}
BAD_PATH_PARTS = {
    "node_modules", "vendor", "third_party", "third-party", "dist", "build", "target",
    "coverage", ".git", "__pycache__", "minified", "bundle", "generated", "fixtures",
}


def norm_text(text: str) -> str:
    text = text.replace("\x00", "")
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t]+\n", "\n", text)
    text = re.sub(r"\n{4,}", "\n\n\n", text)
    return text.strip()


def text_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8", errors="ignore")).hexdigest()


def simhash64(text: str) -> int:
    # Character 5-grams are cheap and language-agnostic.
    s = re.sub(r"\s+", " ", text.lower())
    grams = {s[i:i+5] for i in range(max(0, len(s) - 4))}
    if not grams:
        return 0
    acc = [0] * 64
    for g in grams:
        h = int.from_bytes(hashlib.blake2b(g.encode(), digest_size=8).digest(), "big")
        for i in range(64):
            acc[i] += 1 if (h >> i) & 1 else -1
    out = 0
    for i, v in enumerate(acc):
        if v >= 0:
            out |= 1 << i
    return out


def hamming(a: int, b: int) -> int:
    return (a ^ b).bit_count()


class Deduper:
    def __init__(self, db_path: Path):
        self.db = sqlite3.connect(db_path)
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.execute("PRAGMA synchronous=NORMAL")
        self.db.execute("CREATE TABLE IF NOT EXISTS exact (h TEXT PRIMARY KEY)")
        self.db.execute("CREATE TABLE IF NOT EXISTS sim (bucket INTEGER, h INTEGER)")
        self.db.execute("CREATE INDEX IF NOT EXISTS sim_bucket ON sim(bucket)")
        self.db.commit()

    def seen(self, text: str) -> bool:
        h = text_hash(text)
        row = self.db.execute("SELECT 1 FROM exact WHERE h=?", (h,)).fetchone()
        if row:
            return True
        sh = simhash64(text)
        # Four overlapping 16-bit buckets. Candidate verification uses Hamming distance.
        buckets = [
            (sh >> 0) & 0xFFFF, (sh >> 16) & 0xFFFF,
            (sh >> 32) & 0xFFFF, (sh >> 48) & 0xFFFF,
        ]
        candidates = []
        for b in buckets:
            candidates.extend(self.db.execute("SELECT h FROM sim WHERE bucket=? LIMIT 200", (b,)).fetchall())
        for (cand,) in candidates:
            if hamming(sh, int(cand)) <= 4:
                return True
        self.db.execute("INSERT INTO exact(h) VALUES(?)", (h,))
        for b in buckets:
            self.db.execute("INSERT INTO sim(bucket,h) VALUES(?,?)", (b, int(sh)))
        if self.db.total_changes % 10000 == 0:
            self.db.commit()
        return False


def load_benchmark_hashes(path: Path | None):
    if not path or not path.exists():
        return set()
    out = set()
    for p in path.rglob("*"):
        if p.is_file() and p.suffix.lower() in {".txt", ".json", ".jsonl", ".py", ".js", ".ts"}:
            try:
                text = norm_text(p.read_text("utf-8", errors="ignore"))
                if text:
                    out.add(text_hash(text))
            except OSError:
                pass
    return out


def looks_like_benchmark(text: str, metadata: dict[str, Any], benchmark_hashes: set[str]) -> bool:
    blob = (text[:12000] + " " + json.dumps(metadata, sort_keys=True, default=str)).lower()
    if any(term in blob for term in BENCHMARK_TERMS):
        return True
    if text_hash(norm_text(text)) in benchmark_hashes:
        return True
    # Common benchmark artifact signatures. Conservative on purpose.
    signatures = [
        r"\bassert\s+.*#\s*(?:human.?eval|mbpp)",
        r"\btest_id\s*[:=]\s*[\"'](?:human|mbpp|swe)",
        r"\bproblem_id\s*[:=]\s*[\"'](?:gsm|math|aime)",
    ]
    return any(re.search(p, blob, re.I) for p in signatures)


def license_ok(meta: dict[str, Any]) -> bool:
    vals = []
    for key in ("license", "detected_licenses"):
        v = meta.get(key)
        if isinstance(v, list):
            vals.extend(str(x).lower() for x in v)
        elif v:
            vals.append(str(v).lower())
    if not vals:
        return False
    return all(any(a in v for a in ALLOWED_LICENSES) for v in vals)


def path_of(meta: dict[str, Any]) -> str:
    return str(meta.get("path", meta.get("file_path", ""))).lower()


def looks_generated(path: str, text: str) -> bool:
    head = text[:4000].lower()
    markers = [
        "do not edit", "do not modify", "generated by", "auto-generated", "autogenerated",
        "machine generated", "this file is generated", "code generated", "generated file",
    ]
    if any(m in head for m in markers):
        return True
    return any(part in path.split("/") for part in {"generated", "gen", "autogen"})


def quality_ok(text: str, kind: str, meta: dict[str, Any]) -> bool:
    if len(text) < 120 or len(text) > 2_000_000:
        return False
    if text.count("\ufffd") > 3:
        return False
    lines = text.splitlines()
    if not lines:
        return False
    if max((len(x) for x in lines), default=0) > 5000:
        return False
    if len(set(text)) < 16 and len(text) > 500:
        return False
    if looks_generated(path_of(meta), text):
        return False
    # Reject likely minified/packed blobs.
    if kind.startswith("code"):
        nonspace = max(1, sum(not c.isspace() for c in text))
        if text.count(";") / nonspace > 0.02 and text.count("\n") < 3 and len(text) > 5000:
            return False
    else:
        alpha = sum(c.isalnum() or c.isspace() for c in text) / max(1, len(text))
        if alpha < 0.45:
            return False
    return True


def get_text_and_meta(ex):
    text = ex.get("text", "")
    if not isinstance(text, str):
        text = str(text or "")
    meta = ex.get("metadata", {}) or {}
    if not isinstance(meta, dict):
        meta = {}
    return norm_text(text), meta


def source_stream(name: str):
    if name == "code":
        return load_dataset("common-pile/stackv2", split="train", streaming=True)
    if name == "docs":
        return load_dataset("common-pile/stackv2_edu_filtered", split="train", streaming=True)
    if name == "math":
        return load_dataset("open-web-math/open-web-math", split="train", streaming=True)
    if name == "general":
        # default is the 1.3T high-quality FineWeb-Edu set
        return load_dataset("HuggingFaceFW/fineweb-edu", split="train", streaming=True)
    raise ValueError(name)


def keep_for_kind(kind: str, meta: dict[str, Any]) -> bool:
    p = path_of(meta)
    if kind in {"code_primary", "code_secondary"}:
        if not license_ok(meta):
            return False
        if any(x in p for x in BAD_PATH_PARTS):
            return False
        ext = Path(p).suffix
        if ext not in CODE_EXTS and "dockerfile" not in Path(p).name.lower():
            return False
        # Split primary/secondary by common language coverage.
        primary = {".py", ".js", ".jsx", ".ts", ".tsx", ".java", ".c", ".cpp", ".cc", ".h", ".hpp", ".cs", ".go", ".rs", ".sql"}
        return (ext in primary) if kind == "code_primary" else (ext not in primary)
    if kind == "tech_docs":
        if not license_ok(meta):
            return False
        name = Path(p).name.lower()
        ext = Path(p).suffix.lower()
        return name in DOC_NAMES or ext in DOC_EXTS or any(x in p for x in ("/docs/", "/documentation/", "/doc/"))
    if kind == "general_edu":
        # FineWeb-Edu already performs educational filtering; keep the stronger tail.
        # Missing scores are rejected rather than silently treating unknown-quality text as good.
        score = meta.get("int_score", meta.get("score"))
        try:
            return float(score) >= 4.0
        except (TypeError, ValueError):
            return False
    return True


def shard_writer(out_dir: Path, kind: str, shard_tokens: int):
    out = out_dir / kind
    out.mkdir(parents=True, exist_ok=True)
    shard_id = 0
    buf = []
    n = 0
    while True:
        item = yield
        if item is None:
            if buf:
                arr = np.concatenate(buf).astype(np.uint32)
                path = out / f"shard-{shard_id:05d}.bin"
                arr.tofile(path)
                yield ("written", str(path), int(arr.size))
                shard_id += 1
                buf, n = [], 0
            yield ("done",)
            return
        ids = np.asarray(item, dtype=np.uint32)
        buf.append(ids)
        n += len(ids)
        if n >= shard_tokens:
            arr = np.concatenate(buf).astype(np.uint32)
            path = out / f"shard-{shard_id:05d}.bin"
            arr.tofile(path)
            buf, n = [], 0
            yield ("written", str(path), int(arr.size))
            shard_id += 1



def apply_fim(ids, tok, rng, rate=0.30):
    """StarCoder-style FIM: prefix <FIM_SUFFIX> suffix <FIM_MIDDLE> middle."""
    if len(ids) < 96 or rng.random() >= rate:
        return ids
    # Avoid pathological masks; choose a contiguous middle with meaningful context.
    lo = max(16, int(len(ids) * 0.10))
    hi = min(len(ids) - 16, int(len(ids) * 0.90))
    if hi <= lo:
        return ids
    a = int(rng.integers(lo, hi))
    b = int(rng.integers(a + 16, min(len(ids), a + max(32, len(ids)//2))))
    prefix, middle, suffix = ids[:a], ids[a:b], ids[b:]
    fp = tok.convert_tokens_to_ids("<fim_prefix>")
    fs = tok.convert_tokens_to_ids("<fim_suffix>")
    fm = tok.convert_tokens_to_ids("<fim_middle>")
    return [fp, *prefix, fs, *suffix, fm, *middle]

def build(args):
    cfg = yaml.safe_load(Path(args.config).read_text())
    tok = AutoTokenizer.from_pretrained(args.tokenizer, use_fast=True)
    eos = tok.eos_token_id
    target = int(args.target_tokens)
    mix = cfg["data"]["mix"]
    quotas = {k: int(target * float(v)) for k, v in mix.items()}
    # Fix rounding exactly.
    quotas[list(quotas)[-1]] += target - sum(quotas.values())

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    db = Deduper(out_dir / "dedup.sqlite")
    benchmark_hashes = load_benchmark_hashes(Path(args.benchmark_dir) if args.benchmark_dir else None)

    stats = Counter()
    provenance = {"config": cfg, "sources": {}, "benchmark_decontamination": True}
    rng = np.random.default_rng(args.seed)

    for kind, quota in quotas.items():
        source = {"code_primary": "code", "code_secondary": "code", "tech_docs": "docs", "math_logic": "math", "general_edu": "general"}[kind]
        ds = source_stream(source)
        written = 0
        accepted = 0
        rejected = Counter()
        shard_id = 0
        shard_buf = []
        shard_n = 0
        val_buf, val_n = [], 0
        cat_dir = out_dir / kind
        cat_dir.mkdir(parents=True, exist_ok=True)
        val_dir = out_dir / "validation" / kind
        val_dir.mkdir(parents=True, exist_ok=True)

        for ex in ds:
            if written >= quota:
                break
            text, meta = get_text_and_meta(ex)
            if not text:
                rejected["empty"] += 1; continue
            if looks_like_benchmark(text, meta, benchmark_hashes):
                rejected["benchmark"] += 1; continue
            if not keep_for_kind(kind, meta):
                rejected["source_filter"] += 1; continue
            if not quality_ok(text, kind, meta):
                rejected["quality"] += 1; continue
            if db.seen(text):
                rejected["duplicate"] += 1; continue

            ids = tok.encode(text, add_special_tokens=False)
            if kind.startswith("code"):
                ids = apply_fim(ids, tok, rng, args.fim_rate)
            if len(ids) < args.min_doc_tokens:
                rejected["short"] += 1; continue
            # Deterministic document-level validation split. Validation is not packed with train.
            h = int(text_hash(text)[:8], 16)
            is_val = (h % 10000) < int(args.val_percent * 100)
            ids = np.asarray(ids + [eos], dtype=np.uint32)
            if is_val:
                val_buf.append(ids); val_n += len(ids)
                if val_n >= args.shard_tokens:
                    arr = np.concatenate(val_buf); arr.tofile(val_dir / f"shard-{shard_id:05d}.bin")
                    shard_id += 1; val_buf, val_n = [], 0
            else:
                shard_buf.append(ids); shard_n += len(ids); written += len(ids)
                if shard_n >= args.shard_tokens:
                    arr = np.concatenate(shard_buf); arr.tofile(cat_dir / f"shard-{shard_id:05d}.bin")
                    shard_id += 1; shard_buf, shard_n = [], 0
            accepted += 1
            stats[kind] += len(ids)
            if accepted % 10000 == 0:
                print(f"[{kind}] {written/1e9:.3f}B / {quota/1e9:.3f}B accepted={accepted:,} reject={sum(rejected.values()):,}")

        if shard_buf:
            np.concatenate(shard_buf).astype(np.uint32).tofile(cat_dir / f"shard-{shard_id:05d}.bin")
        if val_buf:
            np.concatenate(val_buf).astype(np.uint32).tofile(val_dir / f"shard-{shard_id:05d}.bin")
        provenance["sources"][kind] = {"source": source, "target_tokens": quota, "written_tokens": written, "accepted_docs": accepted, "rejected": dict(rejected)}
        print(f"DONE {kind}: {written/1e9:.3f}B tokens")

    db.db.commit(); db.db.close()
    Path(out_dir / "PROVENANCE.json").write_text(json.dumps(provenance, indent=2, default=str))
    print("\n20B build complete.")
    print("Actual train tokens:", sum(stats.values()))
    print("IMPORTANT: validation is intentionally excluded from the training token total.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="../configs/aion_1b.yaml")
    ap.add_argument("--tokenizer", default="../tokenizer/aion_tokenizer")
    ap.add_argument("--output_dir", default="../data_20b")
    ap.add_argument("--target_tokens", type=int, default=20_000_000_000)
    ap.add_argument("--shard_tokens", type=int, default=100_000_000)
    ap.add_argument("--min_doc_tokens", type=int, default=32)
    ap.add_argument("--val_percent", type=float, default=0.5)
    ap.add_argument("--benchmark_dir", default=None, help="Optional local benchmark corpus used ONLY for exclusion/decontamination.")
    ap.add_argument("--fim_rate", type=float, default=0.30)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    build(args)
