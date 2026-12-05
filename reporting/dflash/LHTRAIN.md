# LHTRAIN Track A: long-horizon (refreshing) generators on thinking answers (2026-12-04 / 05)

**Question.** The released DFlash drafter drifts on long thinking answers: its acceptance length τ peaks 2–4K tokens
into the answer, then falls (base: 4.49 at 2K → 2.45 at 24K on the thinking test). Can a generator that **re-emits
its LoRA every P answer tokens** prevent that drift, or keep improving with position? And what does the refresh add
over a plain static LoRA trained on the same long data?

**Status.** All five arms are trained (1 epoch each) and evaluated on the thinking test (600 rows) and OOD v4 (1,010
rows), with refresh periods P ∈ {0, 256, 512, 1024, 2048}, both K/V settings and four source controls. One seed per
arm. Track B (24K generator inputs) is a separate report: [`FEAT24K.md`](FEAT24K.md).

Plan: [`dflash_port/lhtrain/PLAN.md`](../../dflash_port/lhtrain/PLAN.md) (decisions D1–D12). Working record:
[`dflash_port/lhtrain/PROGRESS.md`](../../dflash_port/lhtrain/PROGRESS.md). Metric definitions:
[`dflash_port/longhorizon/PLAN.md`](../../dflash_port/longhorizon/PLAN.md) §4.

## Setup

### Data and objective

- **Data:** the 100K Nemotron train rows of the thinking release `t0001-nemotron-100k` (Qwen3-8B, thinking mode,
  T 0.6, 32K cap; [`THINKDATA.md`](THINKDATA.md)). Thinking answers are long: the test answers have a median of 5.5K
  tokens and a mean of 8.5K; 104 of 600 are ≥ 16K, 14 are ≥ 32K.
- **Cut-point rows** (release `t0001-cut-v1`, `scripts/dflash_port/lhtrain/build_cut_release.py`): each training row
  draws a period P ∈ {256, 512, 1024, 2048} (equal rows per P, seeded round-robin) and a refresh point c, uniform over
  the multiples of P below the answer length. The row becomes `input_ids = full[:prompt + c + P]`,
  `prompt_length = prompt + c`, loss on the P answer tokens after c. The generator reads the condition at the
  boundary b = prompt + c and its length input is b. 101,200 rows; 466.7M tokens extracted per epoch, 81.0M
  supervised. Train/eval overlap: 0.
- **Target states:** online extraction (vLLM, File backend, no store). A1–A3 shared one server (GPU 7); A4 and A5
  each had their own (user decision 2026-12-04, after 5 trainers on one server were data-bound).
- **Schedule (all arms):** 1 epoch = 5,556 updates of 18 rows, LR 1e-4, KL loss, warm-up 100, token budget 40,960,
  anchors in proportion to the supervised tokens (`anchor_basis: supervised`). Same seed, data order and draws.

### Arms

| Arm | Adapter | Condition at the refresh point | Trainable params | Train time | W&B |
|---|---|---|---:|---:|---|
| A1 | AMB r64 (shared A, B; generated 64×64 core) | mean of the 1,024 target states before b (window mean) | 23.6M | 10.6 h | ef0c91aa1230798f |
| A2 | static LoRA r64 | — | 8.5M | 10.1 h | f8eb210f57413c70 |
| A3 | AMB r64 | last target state before b | 23.6M | 10.4 h | 9becdeca1bd41885 |
| A4 | big generator r64 (`pt256`) | window mean | 449M | 8.3 h | 5997c04b9d5da0d3 |
| A5 | big generator r64 (`pt256`) | last token | 449M | 7.7 h | e298813d4c8d9e5e |

Conditions use the target's layers 2/10/18/26/34 (20,480 dims). Runs:
`/workspace/yusuf/runs/dflash/think100k/lhtrain-think100k-*-1ep-kl`. References without Track A training: the base
drafter, static r64 NEWMIX-102K and AMB r64 NEWMIX-102K (both trained on no-think data, ≤ 8K).

### Evaluation

`scripts/dflash_port/lhtrain/refresh_eval.py` (identical to `drift.py` for the base drafter): HF target in-process,
anchors every 16th answer position, τ = accepted length per 16-token block including the bonus token (teacher-forced).
- **Refresh:** at c ∈ {0, P, 2P, …} the generator reads the condition at b = prompt + c and emits the adapter for
  answer positions [c, c + P). P = 0 keeps the c = 0 adapter for the whole answer.
- **Recompute** (primary): the drafter's context K/V are recomputed with each new adapter. **Stale:** the context K/V
  of a position come from the adapter active when it was produced, as a server that keeps its cache would have them.
- **Source controls** (generator arms; all recompute):
  - `once`: one refresh at c = P, held to the end.
  - `xrow`: every adapter generated from the previous row's condition (same category, id order) at its own boundary.
  - `pos`: refresh only the length input (condition from the prompt end).
  - `cond`: refresh only the condition (length fixed at the prompt).
- **Metrics** (`scripts/dflash_port/lhtrain/analysis.py` → `output/dflash-lora/lhtrain/analysis/analysis.json`):
  - τ pooled over blocks.
  - τ(t) per 1,024-token answer-position bin.
  - AUG(T) = mean over bins below T of τ(t) − τ_base(t).
  - Fixed-row AUG on rows with answers ≥ T (no survivorship).
  - Δ = paired difference with a 95 % CI: 2,000 bootstrap resamples over rows, stratified by category (test: 4
    categories × 150; OOD: 12 benchmarks).

## Measurements

### τ per arm (recompute)

| Drafter | P | Test τ | OOD v4 τ | Test AUG 8K / 16K / 32K vs base |
|---|---:|---:|---:|---|
| base | — | 3.649 | 3.966 | 0 / 0 / 0 |
| static r64 102K (no-think) | — | 4.225 | 4.416 | +0.43 / +0.67 / +0.81 |
| AMB r64 102K (no-think) | 0 | 4.266 | 4.391 | +0.42 / +0.71 / +0.90 |
| AMB r64 102K (no-think) | 256 | 4.260 | 4.410 | +0.43 / +0.70 / +0.90 |
| **A2 static r64** | — | **5.666** | **5.522** | +0.98 / +1.99 / +4.26 |
| A1 AMB window | 0 | 5.169 | 5.038 | +0.93 / +1.62 / +2.50 |
| A1 AMB window | 256 | 5.794 | 5.617 | +1.08 / +2.10 / +4.50 |
| A3 AMB last | 0 | 5.501 | 5.446 | +1.03 / +1.92 / +3.41 |
| A3 AMB last | 256 | 5.791 | 5.615 | +1.08 / +2.10 / +4.47 |
| A4 big window | 0 | 5.217 | 5.098 | +0.96 / +1.67 / +2.57 |
| **A4 big window** | 256 | **5.885** | **5.687** | +1.16 / +2.19 / +4.59 |
| A5 big last | 0 | 5.565 | 5.437 | +1.09 / +1.96 / +3.52 |
| **A5 big last** | 256 | **5.881** | **5.704** | +1.17 / +2.19 / +4.55 |

P = 512, 1024 and 2048 are within 0.01 of P = 256 for every generator arm on test (OOD: within 0.02).
Example, A4 on test: 5.885 / 5.885 / 5.881 / 5.877 for P = 256 / 512 / 1024 / 2048.

### τ by answer position (test; recompute)

| Drafter | 0K | 2K | 4K | 8K | 12K | 16K | 20K | 24K |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| rows in the bin | 600 | 436 | 341 | 237 | 155 | 103 | 71 | 37 |
| base | 3.62 | 4.49 | 4.24 | 3.61 | 3.02 | 2.68 | 2.55 | 2.45 |
| static r64 102K | 3.76 | 4.71 | 4.74 | 4.40 | 3.95 | 3.54 | 3.35 | 3.28 |
| AMB r64 102K, P=0 | 3.73 | 4.69 | 4.74 | 4.46 | 4.09 | 3.71 | 3.60 | 3.44 |
| A2 static | 3.95 | 5.01 | 5.28 | 5.73 | 6.13 | 6.76 | 7.45 | 9.10 |
| A1 AMB window, P=0 | 4.07 | 5.05 | 5.23 | 5.36 | 5.45 | 5.65 | 5.63 | 5.96 |
| A1 AMB window, P=256 | 4.07 | 5.10 | 5.35 | 5.83 | 6.26 | 6.94 | 7.67 | 9.41 |
| A3 AMB last, P=0 | 4.08 | 5.08 | 5.31 | 5.66 | 5.97 | 6.35 | 6.62 | 7.48 |
| A3 AMB last, P=256 | 4.09 | 5.10 | 5.36 | 5.84 | 6.25 | 6.92 | 7.66 | 9.38 |
| A4 big window, P=0 | 4.13 | 5.08 | 5.22 | 5.43 | 5.54 | 5.67 | 5.63 | 6.04 |
| A4 big window, P=256 | 4.15 | 5.19 | 5.45 | 5.92 | 6.39 | 7.07 | 7.76 | 9.61 |
| A5 big last, P=0 | 4.17 | 5.15 | 5.36 | 5.73 | 5.98 | 6.35 | 6.63 | 7.71 |
| A5 big last, P=256 | 4.17 | 5.19 | 5.45 | 5.92 | 6.36 | 7.02 | 7.71 | 9.56 |

OOD v4 shows the same shapes (rows per bin: 1,010 / 468 / 249 / 135 / 85 / 67 / 49 / 31). Base 3.70 → 4.97 (2K) →
2.81 (16K); A2 4.05 → 5.49 → 6.31; A5 P=256 4.21 → 5.64 → 6.51. Bins past 16K hold few rows, and those rows are
the longest answers. Curves are pooled over the rows alive in each bin; the fixed-row AUG below corrects for that.

### Paired differences (Δτ pooled, 95 % CI; recompute)

**Generators against A2 (static, same data):**

| Comparison | Test | OOD v4 | Test fixed-row AUG 16K (104 rows) |
|---|---|---|---|
| A1 P=0 − A2 | −0.497 [−0.627, −0.382] | −0.484 [−0.636, −0.339] | −0.358 [−0.457, −0.279] |
| A3 P=0 − A2 | −0.165 [−0.251, −0.095] | −0.076 [−0.148, −0.007] | −0.062 [−0.116, −0.011] |
| A4 P=0 − A2 | −0.449 [−0.560, −0.346] | −0.424 [−0.569, −0.287] | −0.312 [−0.377, −0.256] |
| A5 P=0 − A2 | −0.101 [−0.163, −0.046] | −0.086 [−0.168, +0.001] | −0.004 [−0.040, +0.046] |
| A1 P=256 − A2 | +0.128 [+0.088, +0.201] | +0.094 [+0.082, +0.111] | +0.124 [+0.073, +0.221] |
| A3 P=256 − A2 | +0.125 [+0.095, +0.169] | +0.093 [+0.087, +0.099] | +0.117 [+0.081, +0.178] |
| A4 P=256 − A2 | +0.219 [+0.175, +0.286] | +0.165 [+0.154, +0.177] | +0.211 [+0.155, +0.307] |
| A5 P=256 − A2 | +0.215 [+0.180, +0.263] | +0.182 [+0.162, +0.213] | +0.211 [+0.169, +0.274] |
| A2 − static r64 102K | +1.441 [+1.289, +1.594] | +1.106 [+0.933, +1.282] | +1.319 [+1.229, +1.412] |

**Refresh gain (P=256 − P=0), same arm:**

| Arm | Test | OOD v4 |
|---|---|---|
| A1 AMB window | +0.625 [+0.486, +0.782] | +0.578 [+0.436, +0.732] |
| A3 AMB last | +0.290 [+0.204, +0.392] | +0.169 [+0.100, +0.242] |
| A4 big window | +0.667 [+0.540, +0.810] | +0.589 [+0.452, +0.737] |
| A5 big last | +0.316 [+0.254, +0.386] | +0.268 [+0.198, +0.343] |
| AMB r64 102K (no-think, zero-shot) | −0.006 [−0.031, +0.016] | +0.019 [+0.011, +0.027] |

**Condition and adapter contrasts:**

| Contrast | P | Test | OOD v4 |
|---|---:|---|---|
| window − last, AMB (A1 − A3) | 0 | −0.332 [−0.391, −0.279] | −0.407 [−0.498, −0.325] |
| window − last, AMB (A1 − A3) | 256 | +0.003 [−0.017, +0.035] | +0.002 [−0.008, +0.014] |
| window − last, big (A4 − A5) | 0 | −0.347 [−0.418, −0.283] | −0.339 [−0.404, −0.281] |
| window − last, big (A4 − A5) | 256 | +0.004 [−0.012, +0.029] | −0.017 [−0.041, −0.002] |
| big − AMB, window (A4 − A1) | 256 | +0.091 [+0.075, +0.109] | +0.071 [+0.062, +0.078] |
| big − AMB, last (A5 − A3) | 256 | +0.090 [+0.082, +0.098] | +0.089 [+0.072, +0.118] |

### Refresh controls (Δτ against the same arm at the same P unless stated; test, then OOD v4)

| Control | A1 AMB window | A3 AMB last | A4 big window | A5 big last |
|---|---|---|---|---|
| stale − recompute, P=1024 | −0.024 / −0.014 | −0.011 [−0.015, −0.005] / −0.008 | −0.027 [−0.031, −0.023] / −0.006 | −0.013 [−0.017, −0.010] / −0.003 |
| once@256 − P=256 | −0.326 / −0.247 | −0.204 [−0.271, −0.143] / −0.138 | −0.353 [−0.432, −0.288] / −0.303 | −0.227 [−0.281, −0.179] / −0.188 |
| once@1024 − P=1024 | −0.187 / −0.133 | −0.084 / −0.051 | −0.207 / −0.182 | −0.102 / −0.093 |
| xrow − own, P=0 | −0.030 / −0.016 | −0.003 / −0.007 | −0.015 [−0.036, +0.009] / −0.021 | −0.015 [−0.036, +0.010] / −0.009 |
| xrow − own, P=256 | −0.107 / −0.060 | −0.094 [−0.159, −0.039] / −0.064 | −0.126 [−0.169, −0.089] / −0.126 | −0.079 [−0.120, −0.045] / −0.093 |
| share of the refresh gain kept by xrow (test) | 83 % | 68 % | 81 % | 75 % |
| pos (length only) − P=0 | — | — | +0.000 [−0.001, +0.002] / −0.000 | +0.001 / +0.001 |
| cond (condition only) − P=256 | — | — | +0.001 [−0.001, +0.002] / +0.000 | +0.001 / −0.000 |

A1 values without a CI are point differences of the cell τ (CIs in `analysis.json`). pos and cond ran on A4 and A5
only.

### Training-validation τ (cut-point validation rows; P tokens after a refresh point)

| Arm | 500 | 1,000 | 2,000 | 3,000 | 4,000 | 5,000 | 5,556 |
|---|---:|---:|---:|---:|---:|---:|---:|
| A2 static | 4.635 | 4.664 | 4.716 | 4.741 | 4.759 | 4.773 | 4.787 |
| A1 AMB window | 4.677 | 4.713 | 4.794 | 4.822 | 4.841 | 4.865 | 4.872 |
| A3 AMB last | 4.671 | 4.715 | 4.787 | 4.824 | 4.845 | 4.866 | 4.872 |
| A4 big window | 4.732 | 4.774 | 4.858 | 4.901 | 4.939 | 4.964 | 4.971 |
| A5 big last | 4.734 | 4.771 | 4.853 | 4.889 | 4.916 | 4.959 | 4.972 |

(Update 0, the base drafter: 3.767.) Every arm is still rising at the end of the epoch. The two conditions end equal
within each adapter type (A1 4.872 = A3 4.872; A4 4.971 ≈ A5 4.972): these rows are mostly in-answer refresh points.

## Observations (not conclusions)

- **The drift goes away with long thinking training, generator or not.** A2, a static LoRA, rises from 3.95 at the
  answer start to 6.76 at 16K and 9.10 at 24K, where the base falls to 2.45. A2 is +1.44 τ over the static r64 trained
  on short no-think data. The rise with position is a property of what the drafter was trained on (long thinking
  contexts; late thinking text is often repetitive), not of refreshing.
- **Without refresh, every generator is below the static adapter.** P = 0 costs A5 −0.10 and A4 −0.45 against A2, and
  the gap grows with position (test AUG 32K: A5 −0.74, A4 −1.69). The prompt-end adapter is wrong for the deep answer.
  This was the setting the generators were rarely trained in: c = 0 is drawn with probability ≈ P / answer length.
- **With refresh, every generator beats the static adapter, on test and OOD.** Big generator +0.22 (test) / +0.17–0.18
  (OOD); AMB +0.13 / +0.09. The fixed-row view (rows ≥ 16K) gives the same sizes, so this is not a survivorship
  effect.
- **The refresh period hardly matters between 256 and 2048** (≤ 0.01 test, ≤ 0.02 OOD), but a refresh is needed
  throughout the answer: holding one in-answer adapter (once) loses 0.1–0.35, more the earlier it was made.
- **What the refresh carries.** The whole gain comes from the refreshed condition: refreshing only the length input
  gives exactly P = 0, and refreshing only the condition gives exactly P = 256 (A4, A5). A neighbouring row's
  condition at a similar position keeps 68–83 % of the gain. Candidate reading: the condition mostly tells the
  generator where the answer is in its progression (in thinking, how far, which phase); 0.08–0.13 τ is row-specific
  content. At the prompt (P = 0) a same-category donor costs only ≈ 0.015, as NEWMIX found for the 24K router.
- **Condition type.** Window mean and last token end equal once refreshed (A1 ≈ A3, A4 ≈ A5; OOD A4 − A5 −0.017
  [−0.041, −0.002]). At P = 0 the window mean is far worse (−0.33 to −0.41): at c = 0 it is a mean over the prompt's
  last 1,024 tokens, a different input than inside the answer. WINPROBE's advantage of window means for identifying a
  trace did not carry over to acceptance.
- **Adapter.** The big generator leads AMB by ≈ 0.09 at P = 256 on both conditions and both splits (it led by
  +0.054 at NEWMIX-102K short). It also has 19× more trainable parameters.
- **Serving K/V.** Keeping stale K/V across refreshes costs 0.01–0.03 on test and ≤ 0.014 on OOD. A server that does
  not recompute the cache keeps nearly all of the gain.
- **Zero-shot refresh of a model not trained for it** (AMB-102K) changes test τ by ≤ 0.007 and OOD by +0.01–0.02.

## Limitations and open questions

- **One seed per arm**, one epoch, and the training curves are still rising. The generator − static margins (≈ 0.1–0.2)
  are well outside the row-bootstrap CIs, but seed-to-seed spread for these arms is not measured.
- **Teacher-forced τ, not live serving.** The refresh needs a generator call every P tokens and, in recompute mode, a
  re-projection of the drafter's context; neither cost is measured. Live acceptance (vLLM with a refreshing drafter)
  is not implemented.
- **Late bins are thin:** 37 test rows at 24K, 14 rows ≥ 32K. AUG 32K CIs are wide, and late-bin τ (≈ 9–12) comes from
  the longest, often repetitive answers.
- **xrow donor:** the previous row of the same category in id order, at its own boundary (its prompt length + c).
  "Position" and "phase" are not separated: a donor from a different phase (e.g. after `</think>`) was not tested.
- **Not run:** pos/cond on the AMB arms; validation split for Track A (training-validation τ only); P < 256; a
  generator trained with more c = 0 rows (which might close the P = 0 gap); the thinking OOD per benchmark breakdown.
- **Open:** does a static adapter plus a cheap phase signal (e.g. a small set of adapters chosen by position or by
  `</think>`) recover most of the refresh gain? The xrow result suggests most of it is generic. Does a second epoch
  widen or close the generator − static margin?
- **HF snapshots of the Track A runs are not pushed:** the cached HF login on this box cannot create repos under
  erdem-erdem (403), and the push waits for the user. Provenance (`train_command.txt`, `speculators.patch`,
  `vllm_command.txt`) is in each run directory and `output/dflash-lora/lhtrain/vllm-provenance*`.

## Files

- Data release: `datasets/dyn-spec-qwen3-8b-thinking-v1/releases/t0001-cut-v1` (`build_cut_release.py`).
- Recipes: `examples/dflash-lora/lhtrain/{a1_amb_window,a2_static,a3_amb_last,a4_big_window,a5_big_last}.yaml`.
- Training: `scripts/dflash_port/lhtrain/{train.sh,big_arm.sh,extractor.sh}`; logs `output/dflash-lora/lhtrain/logs/`.
- Evaluation: `scripts/dflash_port/lhtrain/{refresh_eval.py,eval_refs.sh,eval_arms.sh,eval_final.sh,eval_sources.sh,eval_sources_one.sh}`;
  outputs `output/dflash-lora/lhtrain/eval/<arm>/<split>/P<P>_<mode>[-<source>]/` (per-row tables `rows.json`).
- Analysis: `scripts/dflash_port/lhtrain/analysis.py` → `output/dflash-lora/lhtrain/analysis/analysis.json`.
