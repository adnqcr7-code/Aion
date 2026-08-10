# DECISION.md — Final sign-off before training starts

## Confirmed by Adnan

- **Vocab: 49,152** (StarCoder-family, code-oriented) — approved, supersedes the earlier 32k Llama2-tokenizer plan.
- **Data mix: 60% primary code / 10% secondary code / 10% tech docs / 10% math / 10% general** — approved, supersedes the earlier 3-way 47.5/32.5/20 split.

## The one open gap, and how it's resolved

The design doc's own staged plan calls for a 50M-150M real-code ablation (Stage 2) before freezing the 1B architecture (Stage 3). That stage had not run — only the tiny synthetic pilot (Stage 1) had. Both the design doc and research report say this explicitly in their own Limitations sections.

**Resolution: run both in parallel, not sequentially.**

1. **Start the 1B baseline run now**, with `aux_code_objectives: false` in `configs/aion_1b.yaml`. This is the safe path — standard architecture (GQA, QK-norm, RMSNorm, SwiGLU, RoPE), no unvalidated auxiliary losses in the loss function. This is defensible to start immediately.

2. **Run `research/stage2_real_code_ablation.py` alongside it**, on a separate (smaller, cheaper) GPU/TPU session. It reuses the real `AION1B` architecture and the real AST-derived labeler (`research/code_objectives.py`) — not toy stand-ins — at 50-150M scale on real Python code, with the same promotion rule as the synthetic pilot (≥3pp gain on the targeted metric, ≤10% LM loss regression).

3. **Decide based on Stage 2's output** (`reports/stage2_real_code_results.json`), while the 1B run's sunk cost is still low (first day or two):
   - All three objectives confirmed on real code → restart the 1B run with `aux_code_objectives: true`.
   - Only some confirmed → restart with only those specific objectives active (the model/config already support enabling them individually via the per-objective weights).
   - None confirmed → keep the 1B baseline running as-is, no restart needed.

This avoids the two bad outcomes: blocking the real run for days waiting on a validation stage, or locking in unvalidated auxiliary losses into an expensive 20B-token run.

## What "final" means right now

- `configs/aion_1b.yaml`: aux objectives OFF by default, precision comment fixed to reflect what `train.py` actually does (runtime bf16/fp16 detection, not a hardcoded per-device value).
- `model/aion_model.py`: unchanged — already correctly defaults `aux_code_objectives=False` at the class level; the YAML was the only place it was being overridden to `true`.
- `research/stage2_real_code_ablation.py`: new, runs the real validation this plan depends on.
- Design doc and research report: unchanged in substance — they were already honest about this gap. This file is the resolution, not a rewrite.

## Before you hit go

- [ ] Confirm `configs/aion_1b.yaml` shows `aux_code_objectives: false`
- [ ] Confirm your data pipeline has produced at least some real code shards under `data/code/` — Stage 2 needs real files, not just the 1B run
- [ ] Kick off the 1B baseline training run (see README.md → Training)
- [ ] Kick off Stage 2 on a separate session: `python research/stage2_real_code_ablation.py --code_dir ../data/code/stack_v2 --steps 2000 --model_scale 100m`
- [ ] Check `reports/stage2_real_code_results.json` within the first day or two and decide on a restart before too much 1B budget is spent
