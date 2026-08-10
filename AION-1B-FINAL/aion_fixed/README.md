# AION-1B Coding Model, Fixed Build

This replaces the original AION v2 experimental implementation with a smaller,
more stable 1B-class architecture and a data pipeline designed around coding.

## Model

- 0.982B parameters with the default configuration
- 21 Transformer blocks
- 2048 hidden size
- 16 query heads / 4 KV heads (GQA)
- 5120 SwiGLU intermediate size
- 49,152-token code-oriented tokenizer
- 8,192-token context
- RMSNorm
- QK normalization
- RoPE with a long-context-friendly theta
- fused PyTorch SDPA/FlashAttention-style kernels when supported
- tied input/output embeddings
- scaled residual output initialization
- no differential-attention, spectral-normalization, or fake structure features

The original AION v2 stacked several experimental ideas, and some were not
actually wired into the forward pass. This build favors components with a clear
implementation and stable optimization behavior.

## 20B-token corpus

The default mix is:

- 60% permissively licensed code
- 10% secondary programming languages
- 10% technical documentation
- 10% mathematics
- 10% general educational text

The builder streams public datasets instead of requiring a giant raw download.
It performs normalization, license filtering, generated/minified-code filtering,
exact deduplication, SimHash near-duplicate filtering, benchmark/test
contamination filtering, tokenization, FIM transformation, document-level
validation splitting, and provenance logging.

### Benchmark contamination policy

The training pipeline does **not** download benchmark questions or answers.
It rejects common benchmark identifiers and can additionally scan a local
benchmark directory solely for exclusion hashes. The benchmark directory is
never used as training data.

This is not a mathematical proof of zero contamination. Web corpora can contain
copies of benchmark material without identifying it as a benchmark. The audit
step is therefore mandatory, and the safest evaluation setup is to keep your
private test set completely outside the training machine/data directory.

## Recommended sources

The default code source is Common Pile's open-license-filtered Stack v2. The
technical-doc source is its educationally filtered Stack v2 derivative. Math
comes from OpenWebMath. General educational text comes from FineWeb-Edu.

Check each dataset's current license/terms before commercial distribution.

## Build

1. Install dependencies:

```bash
pip install -r requirements.txt
```

2. Freeze the code tokenizer:

```bash
cd tokenizer
python setup_tokenizer.py
```

3. Build 20B tokens:

```bash
cd data_pipeline
python build_20b_dataset.py \
  --config ../configs/aion_1b.yaml \
  --tokenizer ../tokenizer/aion_tokenizer \
  --output_dir ../data_20b \
  --target_tokens 20000000000
```

For stronger decontamination, give it a local directory containing copies of
the benchmark/test files you want excluded:

```bash
python build_20b_dataset.py ... --benchmark_dir /path/to/benchmark_corpus
```

4. Audit before training:

```bash
cd ../tools
python audit_dataset.py --data ../data_20b --tokenizer ../tokenizer/aion_tokenizer
```

Do not start training if the audit fails.

## Training

Single GPU example:

```bash
cd training
python train.py \
  --config ../configs/aion_1b.yaml \
  --data ../data_20b \
  --micro_batch 1 \
  --grad_accum 128
```

For DDP:

```bash
torchrun --nproc_per_node=8 train.py \
  --config ../configs/aion_1b.yaml \
  --data ../data_20b \
  --micro_batch 1 \
  --grad_accum 16
```

The effective token batch is:

`micro_batch × 8192 × grad_accum × GPU_count`

The script calculates the number of optimizer steps from that value and the
20B target. Resume uses `--resume`.

## Important

The 20B target means **20 billion training tokens**, not 20 GB of files. The
resulting binary corpus will be substantially larger than 20 GB because token
IDs, metadata, validation shards, and multiple source categories are stored.

Also, do not train on the benchmark directory. It exists only for exclusion.
That distinction is surprisingly easy for humans to mess up, which is why the
pipeline is annoyingly explicit about it.


## Research update: code-native objectives

AION now contains optional training-only heads for three objectives that survived a controlled pilot: program dynamics/state prediction, semantic entity tracking, and hierarchical program representation. Progressive refinement and minimal semantic editing were tested but not promoted because the pilot formulation caused unacceptable language-model loss regression. See `reports/AION_1B_Research_Report.md`.

The promoted heads do not turn AION into an agent. They are auxiliary training signals. Normal inference remains a single decoder-only model. `research/test_invented_techniques.py` reproduces the cheap screening experiment, while `research/code_objectives.py` provides token-aligned Python labels without executing arbitrary source code.
