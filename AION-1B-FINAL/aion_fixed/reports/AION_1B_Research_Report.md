# AION-1B: Research Report on Code-Native Learning Objectives

## Abstract

AION-1B is intended to be a small language model built specifically for programming rather than a general model with a coding label attached to it. The main question behind this version of AION is simple: **can a roughly one-billion-parameter model use additional signals about program structure and behavior to build better internal representations of code without giving up normal language-model performance?**

To explore that question, I tested several ideas borrowed from other areas of machine learning. The ideas were not copied directly from image, video, or audio models. Instead, their underlying principles were translated into programming: temporal consistency became program-state consistency; object permanence became entity tracking; multi-scale audio representations became hierarchical code structure; and iterative image refinement became progressive code refinement.

The first controlled ablation was deliberately small and synthetic. It was used as a falsification test, not as a claim about final AION-1B performance. Three ideas survived the promotion rule: **program dynamics/state prediction, semantic entity tracking, and hierarchical program representation**. Progressive refinement and minimal semantic editing were rejected for this version because they caused a large regression in the normal language-model objective in the controlled test.

The promoted objectives are now implemented as optional training-only auxiliary heads in the AION model. They do not change normal inference: AION remains a single text-in/text-out language model.

## 1. Research goal

The goal is not to build an agent around AION. AION is the model.

The project is therefore focused on model-level learning and representation. The desired result is a model that is unusually good at understanding, generating, debugging, and transforming source code for its size.

The working hypothesis is:

> Programming-specific structural and behavioral objectives can improve the internal representations of a compact language model while preserving its normal next-token modeling ability.

## 2. Ideas investigated

### 2.1 Program dynamics / state prediction

Video generation models have to maintain consistency through time. A program has a similar property: every statement changes or preserves a program state.

For code, this becomes a prediction problem:

`state_t + code_operation -> state_(t+1)`

AION receives an auxiliary target describing the coarse program state or state phase associated with each token. The first implementation uses bounded, token-aligned state labels and does not execute arbitrary training code.

The important point is that the model is encouraged to represent **what the program is doing**, not only what token tends to follow another token.

### 2.2 Semantic entity tracking

Vision systems often learn object permanence: the same object remains identifiable across frames even when its appearance or position changes.

The programming analogue is tracking the same variable, function, class, or other identifier across a file.

AION therefore has an optional entity head. Tokens referring to the same named program entity receive a shared bounded identity label within an example.

This is intended to strengthen long-range references such as:

- variable definition -> later use
- function definition -> call site
- class definition -> instance use
- imported symbol -> later reference

### 2.3 Hierarchical program representation

Audio and vision systems frequently benefit from representations at multiple scales. Code naturally has a hierarchy too:

`token -> expression -> statement -> block -> function -> module`

AION's hierarchy objective supplies a coarse AST-derived depth signal for Python examples. The signal is not exposed during normal generation. It is used only to encourage hidden states to preserve structural information.

### 2.4 Progressive code refinement

Image generation suggested another idea: instead of treating generation as a single jump to the final result, teach the model to move through progressively improved representations.

In the pilot, this was tested as a masked/refinement objective. It was rejected for the current AION architecture because the simple formulation strongly interfered with ordinary language-model training.

That does not prove refinement is useless. It means the particular formulation tested here was not good enough to justify adding it to a 1B model.

### 2.5 Minimal semantic editing

Another idea borrowed from image editing was to change one requested property while preserving unrelated properties.

For code, this means changing behavior while preserving names, interfaces, formatting, and surrounding structure.

The first pilot formulation again caused a large language-model loss regression, so it was rejected rather than being forced into AION for the sake of having more features.

## 3. Controlled ablation

The experiment used a tiny transformer and generated programming examples. It was intentionally independent of public coding benchmarks. No benchmark questions or benchmark answer keys were included.

The test compared a normal next-token baseline against each proposed objective and a combined variant.

Promotion rule:

1. The targeted held-out objective must improve by at least 3 percentage points over the baseline.
2. Normal language-model loss regression must be no more than 10%.
3. A combined model must also stay within the 10% language-model regression limit.

The experiment was run for 50 optimizer steps on CPU with a very small model. This is a screening experiment, not a final performance evaluation.

## 4. Results

| Variant | LM loss | State accuracy | Entity accuracy | Hierarchy accuracy | Refinement | Edit |
|---|---:|---:|---:|---:|---:|---:|
| Baseline | 0.2985 | 20.0% | 26.7% | 7.3% | 0.0% | 0.0% |
| Dynamics | 0.3111 | **100.0%** | 40.0% | 29.8% | 6.7% | 6.7% |
| Entity | 0.3135 | 20.0% | **100.0%** | 6.7% | 0.0% | 0.0% |
| Hierarchy | 0.3043 | 33.3% | 26.7% | **100.0%** | 0.0% | 0.0% |
| Refinement | 0.8026 | 11.2% | 25.4% | 30.2% | 20.3% | 20.3% |
| Minimal edit | 0.8302 | 27.4% | 4.7% | 9.7% | 20.6% | 20.6% |
| Combined | 0.9733 | 100.0% | 100.0% | 100.0% | 34.8% | 34.8% |

The baseline LM loss was 0.2985. Dynamics, entity, and hierarchy stayed within the 10% regression limit while producing large gains on their intended held-out objectives. Refinement and minimal editing did not pass the language-model criterion. The naive combined objective was also rejected because its LM loss increased by more than 200% relative to the baseline.

### Promotion decision

**Promoted:**

- Program dynamics / state prediction
- Semantic entity tracking
- Hierarchical program representation

**Rejected for this version:**

- Progressive code refinement
- Minimal semantic editing
- The tested all-objectives combined weighting

This is intentionally conservative. AION should not collect techniques simply because they sound impressive.

## 5. AION model changes

The main AION model now contains optional training-only heads for:

- state prediction
- entity prediction
- hierarchy prediction

The heads are disabled unless `aux_code_objectives` is enabled and matching token-aligned targets are provided.

This keeps deployment simple:

`tokens -> AION Transformer -> next-token logits`

The auxiliary heads are a training mechanism, not an agent or external runtime.

## 6. Data requirements

The 20B-token corpus remains benchmark-independent. The dataset builder:

- filters source quality
- rejects likely benchmark material
- supports a local benchmark corpus for exclusion only
- performs exact and near-duplicate filtering
- keeps validation documents separated from training documents
- records source provenance
- does not generate benchmark answers

The current corpus target is 20B training tokens with a strong coding emphasis.

The structural objectives should be applied only where reliable labels can be produced. For the first implementation, Python has a standard-library AST/tokenizer path. Other languages should be added through language-specific parsers rather than guessing syntax labels with another model.

## 7. Why the model is still a normal language model

AION is not an agent.

There is no required planner, external memory, browser, execution broker, or second model. The core model is still a decoder-only Transformer and can be packaged and served as a normal Ollama model.

The difference is in the training pressure placed on the hidden representation.

The intended identity of AION is therefore:

> **A compact code-native language model trained to represent program structure, program state, and persistent program entities in addition to ordinary token-level language statistics.**

## 8. Limitations

The pilot experiment is deliberately small. It cannot establish that AION-1B will beat another production 1B model on real programming evaluations.

The results only justify taking the three promoted ideas into the next experiment.

The next validation stage should use real open-license code, held-out repositories, multiple programming languages, longer contexts, and controlled ablations at roughly 50M-150M parameters before scaling the winning recipe to 1B.

The evaluation set must remain completely isolated from the 20B-token training corpus. Public benchmark contamination should be checked using both benchmark metadata/signatures and exact/near-duplicate comparison against the final training corpus.

## 9. Proposed AION-1B training objective

For examples that contain reliable auxiliary labels:

`L = L_LM + lambda_state L_state + lambda_entity L_entity + lambda_hierarchy L_hierarchy`

The auxiliary losses should be masked so that unlabeled tokens do not contribute. Initial weights should stay small and be tuned using held-out loss rather than intuition.

A practical starting point is:

- language modeling: 1.00
- state objective: 0.20
- entity objective: 0.15
- hierarchy objective: 0.15

These are starting values, not claimed optimal values.

## 10. Conclusion

The useful result from this experiment is not that every idea worked. Most did not survive the screening criteria.

The useful result is that three ideas produced strong task-specific learning without destroying the normal language-model objective: program dynamics, semantic entity tracking, and hierarchical structure.

That gives AION a clearer research identity than simply making another small code model. The next version should focus on making these three signals reliable across real programming languages and real repositories, then measure whether the improvement survives at larger scale.

AION should earn its architecture through experiments rather than through a list of fashionable techniques.
