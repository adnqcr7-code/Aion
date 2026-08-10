"""
Downloader for the packaged HuggingFace datasets: The Stack v2 (smol/dedup),
Stack-Edu, FineMath, OpenWebMath, FineWeb-Edu, Wikipedia.

These are NOT crawled -- they're already-prepared datasets, downloaded via
HuggingFace's `datasets` / `huggingface_hub` libraries. This is faster and
more reliable than re-scraping the web for data that's already been
collected, cleaned to some degree, and licensed for this use.

Every shard/file is tracked in StateManager so a killed session resumes
exactly where it left off instead of re-downloading gigabytes.

USAGE NOTE FOR ADNAN: before running this for real, confirm the exact
dataset names/subset names your researcher's report comes back with --
"train-smol" vs "dedup" subset naming may have changed. Search
huggingface.co/datasets/bigcode/the-stack-v2 directly to confirm.
"""

import os
import sys
import time
import logging
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from state_manager import StateManager

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.FileHandler("/home/claude/aion-data-pipeline/logs/downloader.log"),
        logging.StreamHandler(),
    ],
)
log = logging.getLogger("downloader")

DB_PATH = "/home/claude/aion-data-pipeline/state/pipeline_state.db"
OUTPUT_ROOT = "/home/claude/aion-data-pipeline/raw_data"

# ---- dataset registry ----
# Each entry: HF repo id, subset/config name (if any), target output subdir,
# and which content field(s) hold the actual text -- varies per dataset.
# CONFIRM THESE against the actual dataset cards before running at scale;
# HF dataset configs change names over time.
DATASETS = [
    {
        "name": "stack_v2_smol",
        "repo_id": "bigcode/the-stack-v2-dedup",  # VERIFY exact repo name before running
        "config": None,
        "text_field": "content",
        "languages_filter": [
            "Python", "JavaScript", "Java", "C++", "C", "TypeScript",
            "Go", "Rust", "SQL", "HTML", "CSS", "Shell", "C#", "PHP",
            "Ruby", "Kotlin", "Swift", "R", "Scala",
        ],
        "output_dir": "code/stack_v2",
        "streaming": True,  # Stack v2 is huge; never load fully into memory
    },
    {
        "name": "stack_edu",
        "repo_id": "HuggingFaceTB/stack-edu",  # VERIFY exact repo name
        "config": None,
        "text_field": "content",
        "output_dir": "code/stack_edu",
        "streaming": True,
    },
    {
        "name": "finemath_4plus",
        "repo_id": "HuggingFaceTB/finemath",
        "config": "finemath-4plus",
        "text_field": "text",
        "output_dir": "math/finemath",
        "streaming": True,
    },
    {
        "name": "openwebmath",
        "repo_id": "open-web-math/open-web-math",
        "config": None,
        "text_field": "text",
        "output_dir": "math/openwebmath",
        "streaming": True,
    },
    {
        "name": "fineweb_edu",
        "repo_id": "HuggingFaceFW/fineweb-edu",
        "config": "default",
        "text_field": "text",
        "output_dir": "general/fineweb_edu",
        "streaming": True,
    },
    {
        "name": "wikipedia",
        "repo_id": "wikimedia/wikipedia",
        "config": "20231101.en",  # VERIFY latest snapshot date at run time
        "text_field": "text",
        "output_dir": "general/wikipedia",
        "streaming": True,
    },
]

SHARD_SIZE_RECORDS = 50_000  # records per output shard file
MAX_RETRIES = 3
RETRY_BACKOFF_SECONDS = 30


def write_shard(records, output_path, shard_index):
    """Write a batch of text records to a JSONL shard file."""
    import json
    shard_path = f"{output_path}/shard_{shard_index:06d}.jsonl"
    with open(shard_path, "w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    return shard_path


def process_dataset(ds_config, state: StateManager):
    """
    Stream one dataset, dedup + shard it, with resume support.

    Resume model: each source record gets a source_id of
    f"{dataset_name}:{record_index}". Before processing, we check
    already_done() -- if the run was interrupted partway through, we skip
    everything already written and continue from the first unprocessed index.
    """
    from datasets import load_dataset

    name = ds_config["name"]
    output_dir = os.path.join(OUTPUT_ROOT, ds_config["output_dir"])
    os.makedirs(output_dir, exist_ok=True)

    log.info(f"[{name}] starting/resuming")

    # Recover anything stuck 'in_progress' from a crashed prior run
    stuck = state.get_stuck_in_progress(source_type=f"download:{name}")
    if stuck:
        log.warning(f"[{name}] found {len(stuck)} stuck in_progress records from a prior crash, will retry")

    try:
        ds = load_dataset(
            ds_config["repo_id"],
            ds_config.get("config"),
            split="train",
            streaming=ds_config.get("streaming", True),
        )
    except Exception as e:
        log.error(f"[{name}] failed to open dataset: {e}")
        return

    lang_filter = ds_config.get("languages_filter")
    text_field = ds_config["text_field"]

    buffer = []
    shard_index = 0
    kept_count = 0
    skipped_dup_count = 0
    idx = 0

    for record in ds:
        source_id = f"{name}:{idx}"
        idx += 1

        # Resume: skip anything already successfully processed
        if state.already_done(source_id):
            continue

        # Optional language filter (code datasets)
        if lang_filter and record.get("lang") not in lang_filter and record.get("language") not in lang_filter:
            continue

        text = record.get(text_field, "")
        if not text or len(text.strip()) < 20:
            continue

        content_hash = state.hash_content(text.encode("utf-8", errors="ignore"))

        state.mark_in_progress(source_id, f"download:{name}")

        if state.is_duplicate(content_hash):
            skipped_dup_count += 1
            state.mark_done(source_id, content_hash, 0)  # tracked as done, 0 bytes kept
            continue

        state.register_content(content_hash, source_id)
        buffer.append({"source_id": source_id, "text": text})
        state.mark_done(source_id, content_hash, len(text.encode("utf-8")))
        kept_count += 1

        if len(buffer) >= SHARD_SIZE_RECORDS:
            write_shard(buffer, output_dir, shard_index)
            log.info(f"[{name}] wrote shard {shard_index} ({len(buffer)} records, {kept_count} kept total, {skipped_dup_count} dupes skipped)")
            shard_index += 1
            buffer = []

    if buffer:
        write_shard(buffer, output_dir, shard_index)
        log.info(f"[{name}] wrote final shard {shard_index} ({len(buffer)} records)")

    log.info(f"[{name}] DONE. kept={kept_count} dupes_skipped={skipped_dup_count}")


def run_all(target_datasets=None):
    state = StateManager(DB_PATH)
    datasets_to_run = DATASETS
    if target_datasets:
        datasets_to_run = [d for d in DATASETS if d["name"] in target_datasets]

    for ds_config in datasets_to_run:
        attempt = 0
        while attempt < MAX_RETRIES:
            try:
                process_dataset(ds_config, state)
                break
            except Exception as e:
                attempt += 1
                log.error(f"[{ds_config['name']}] attempt {attempt} failed: {e}")
                if attempt < MAX_RETRIES:
                    log.info(f"[{ds_config['name']}] retrying in {RETRY_BACKOFF_SECONDS}s...")
                    time.sleep(RETRY_BACKOFF_SECONDS)
                else:
                    log.error(f"[{ds_config['name']}] giving up after {MAX_RETRIES} attempts")

    log.info("=== ALL DATASETS PROCESSED ===")
    log.info(f"Total unique bytes kept: {state.total_unique_bytes() / 1e9:.2f} GB")


if __name__ == "__main__":
    # Example: run everything
    #   python hf_downloader.py
    # Or run a subset:
    #   python hf_downloader.py stack_v2_smol finemath_4plus
    targets = sys.argv[1:] if len(sys.argv) > 1 else None
    run_all(targets)
