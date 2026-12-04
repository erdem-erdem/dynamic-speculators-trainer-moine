# FEAT24K: generator inputs on NEWMIX 24K (LHTRAIN Track B, 2026-12-04)

**Question.** The NEWMIX 24K big generator (B0) reads the last prompt token's target states (layers 2/10/18/26/34,
20,480 dims). Does a prompt-wide input do better? Two inputs were tested, with everything else held equal (big
generator r64, `pt256`, KL + D-PACE, 3 epochs = 4,000 updates of 18 rows, LR 1e-4, the same seed, rows and store):

- **B1, target mean pool (`tmean`)**: the same layers averaged over all prompt tokens (fp32 mean of the bf16 states,
  20,480 dims, no normalisation).
- **B2, UltraBERT-150M (`ultrabert150m`)**: the prompt text (the Qwen prompt tokens decoded verbatim) encoded by
  UltraBERT-150M, mean over non-special tokens, hidden layers 12/18/24 concatenated (2,304 dims).

**Status.** Training and offline evaluation (validation, test and OOD v4) are complete. The reading controls
(domain-mean ΔW, the GENDIAG stage probe) have **not** run yet: they are queued until a GPU frees up (all eight are
on LHTRAIN Track A until ≈ 23:00 UTC).

Plan: [`dflash_port/lhtrain/PLAN.md`](../../dflash_port/lhtrain/PLAN.md) §4. Working record:
[`dflash_port/lhtrain/PROGRESS.md`](../../dflash_port/lhtrain/PROGRESS.md).

## Setup

| | B0 (existing) | B1 tmean | B2 UltraBERT |
|---|---|---|---|
| Generator input | last prompt token, layers 2–34 | mean over prompt tokens, layers 2–34 | UltraBERT-150M text mean, layers 12/18/24 |
| Width | 20,480 | 20,480 | 2,304 |
| Run | `newmix24k-generator-attn-r64-3ep-kl-pt256` | `…-pt256-tmean` | `…-pt256-ub150` |
| W&B | c329254dd019bee9 | afb80b1465d80a00 | a975d3f5b29f25f6 |

- Features are precomputed (`scripts/dflash_port/feat24k/build_features.py`) and looked up by the sha256 of the prompt
  token ids, for training, validation, test and OOD alike (`src/speculators/generator/summary_features.py`). A
  missing prompt is an error. Every run records its features' identity (`summary_features.json`), and evaluation
  refuses a run trained with other features.
  - tmean: 27,410 prompts (sha256 `9d0277d2…`). It covers every row with states in the newmix24k store: the training
    pool, the stored evaluation rows and OOD v4.
  - ultrabert150m: 51,410 prompts (sha256 `4024b4bf…`).
- Recipes: `examples/dflash-lora/feat24k/generator_r64_24k_{tmean,ub150}.yaml` (B0's recipe plus the features block).
- Metrics, as in every NEWMIX report:
  - τ = accepted length per 16-token block, including the verifier's bonus token.
  - "all" = macro mean over the 6 domains; for OOD v4, over the 12 benchmarks.
  - Δ = paired difference, with a 95 % bootstrap CI (5,000 resamples, stratified by domain).
- Analysis: `scripts/dflash_port/feat24k/analysis.py`, which writes `output/dflash-lora/feat24k/analysis/analysis.json`.

## Measurements

### τ per split

| Arm | Validation | Test | OOD v4 |
|---|---:|---:|---:|
| Base drafter | 5.996 | 5.859 | 6.161 |
| Static r64 | 6.228 | 6.102 | 6.386 |
| AMB r64 | 6.263 | 6.131 | 6.363 |
| B0 generator (last token) | 6.290 | 6.163 | 6.367 |
| **B1 generator (target mean pool)** | **6.296** | **6.164** | **6.369** |
| **B2 generator (UltraBERT-150M)** | **6.299** | **6.159** | **6.381** |

### Paired differences (Δτ, 95 % CI)

| Comparison | Validation | Test | OOD v4 |
|---|---|---|---|
| B1 − B0 | +0.007 [−0.004, +0.018] | +0.002 [−0.010, +0.013] | +0.003 [−0.012, +0.019] |
| B2 − B0 | +0.010 [−0.002, +0.021] | −0.004 [−0.017, +0.009] | +0.014 [−0.002, +0.030] |
| B1 − B2 | −0.003 [−0.014, +0.009] | +0.005 [−0.006, +0.017] | −0.011 [−0.027, +0.004] |
| B1 − static | +0.068 [+0.052, +0.085] | +0.063 [+0.046, +0.079] | −0.017 [−0.035, +0.001] |
| B2 − static | +0.071 [+0.055, +0.087] | +0.057 [+0.042, +0.072] | −0.005 [−0.023, +0.012] |
| B0 − static | +0.061 [+0.045, +0.077] | +0.061 [+0.045, +0.077] | −0.019 [−0.038, −0.001] |
| B1 − AMB | +0.033 [+0.019, +0.047] | +0.033 [+0.019, +0.048] | +0.006 [−0.012, +0.024] |
| B2 − AMB | +0.036 [+0.022, +0.050] | +0.028 [+0.014, +0.042] | +0.018 [+0.000, +0.034] |

### Per domain, test, against B0 (Δτ, 95 % CI)

| Domain | B1 − B0 | B2 − B0 |
|---|---|---|
| math | −0.017 [−0.044, +0.010] | −0.017 [−0.048, +0.014] |
| code | +0.001 [−0.039, +0.037] | +0.008 [−0.039, +0.054] |
| science | +0.012 [−0.013, +0.035] | −0.011 [−0.040, +0.018] |
| chat | −0.005 [−0.022, +0.011] | −0.010 [−0.028, +0.007] |
| roleplay | −0.011 [−0.031, +0.009] | −0.011 [−0.029, +0.008] |
| formal | +0.030 [−0.006, +0.069] | +0.018 [−0.019, +0.056] |

Against static on test, both inputs are clearly ahead on formal: B1 +0.258 [+0.201, +0.322], B2 +0.246
[+0.194, +0.300]. B2 is also ahead on roleplay (+0.046) and code (+0.055). Neither moves math or chat.

On OOD v4, no single benchmark separates B1 or B2 from B0: every per-benchmark CI includes zero.

### Training-validation τ (600 validation rows)

| Arm | 500 | 1,000 | 2,000 | 3,000 | 4,000 |
|---|---:|---:|---:|---:|---:|
| Static r64 | 6.147 | 6.176 | 6.198 | 6.212 | 6.220 |
| AMB r64 | 6.162 | 6.194 | 6.212 | 6.235 | 6.254 |
| B0 | 6.175 | 6.215 | 6.242 | 6.267 | 6.283 |
| B1 | 6.173 | 6.208 | 6.240 | 6.267 | 6.288 |
| B2 | 6.175 | 6.205 | 6.241 | 6.252 | 6.291 |

All three generators are still rising at update 4,000, as B0 was.

## Observations (not conclusions)

- **B1 and B2 match B0 on every split.** No difference against B0 is distinguishable from zero (validation, test,
  OOD v4, or any test domain).
- **Inputs differ, outcome does not.** UltraBERT reads only the prompt text, has 9× fewer dimensions and is computed
  by a separate 150M model, yet it lands within ±0.015 τ of the last-token target state. At 24K, the generator's
  accuracy is not limited by which of these three prompt summaries it receives.
- **OOD.** B0 is the only generator whose gap to static excludes zero on OOD v4 (−0.019 [−0.038, −0.001]). B1's
  interval just reaches zero (−0.017 [−0.035, +0.001]), and B2 sits closest to static (−0.005 [−0.023, +0.012]).
  B2 − B0 on OOD is +0.014 [−0.002, +0.030], so the difference between the two is not resolved.
- **B1 and B2 both beat AMB r64** on validation and test. On OOD v4, B2 − AMB is +0.018 [+0.000, +0.034].

## Limitations and open questions

- One seed per arm. Earlier seed-to-seed spread on NEWMIX 24K is not measured for the generator. The differences
  against B0 are of the same size as the bootstrap half-width (≈ 0.011–0.016), which covers row resampling only, not
  training noise.
- **Reading controls pending.** Is the per-row part of ΔW larger with a prompt-wide input than with B0's last token?
  The domain-mean ΔW control and the GENDIAG probe will answer this; they run when a GPU is free.
- UltraBERT variant: one choice (150M, layers 12/18/24, mean pool) was tested, without a sweep. WINPROBE ranked U150-ctx
  highest on whitened retrieval, but that is retrieval, not acceptance.
- tmean covers only prompts whose states are in the newmix24k store. That is every row the runs used, but the
  features file cannot serve rows outside that store.
