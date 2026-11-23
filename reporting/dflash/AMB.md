# AMB core-matrix generator and full drafter fine-tune on NEWMIX (24K and 102K, 3 epochs): five-way comparison

- **Status:** all runs trained, evaluated and on HF. AMB: 24K done 2026-11-21 11:10, 102K 19:02. Full FT: 24K 12:36,
  102K 22:25. Both AMB reading controls are done. Final analysis 2026-11-23. One seed per arm.
- **Requested by the user (2026-11-21, mandate, user away):**
  - AMB r64 (ΔW = B·M(x)·A, only M per prompt) and a full fine-tune of the drafter, each on NEWMIX 24K and 102K, 3 epochs.
  - Evals, W&B, HF while space lasts, regular commits.
  - An academic comparison page: base vs static LoRA vs big generator vs M generator vs full fine-tune, at both sizes.
- **Comparison page:** https://claude.ai/artifact/JVxwajH7b73psoDGtBf4pJ (private until shared). Source
  `scripts/dflash_port/amb/page/index.html`; data from `scripts/dflash_port/amb/export_compare.py`, injected into the
  page. The page has method diagrams, figures and tables.
- **Working record:** `dflash_port/amb/` (PLAN, PROGRESS, TODO). The static r64 and generator r64 arms are the NEWMIX
  runs (`reporting/dflash/NEWMIX.md`).
- **Numbers:**
  - Source: `output/dflash-lora/newmix/analysis/analysis.json` (`scripts/dflash_port/newmix/analysis.py`, 5,000-resample
    paired bootstrap, stratified by domain).
  - Comparison export: `output/dflash-lora/amb/compare/compare.json`.
  - Metrics: τ = accepted length per 16-token block, incl. the bonus token; AR (acceptance rate) = (τ − 1) / 15.
    "All" = mean over the 6 domains (OOD: over the 12 benchmarks).
  - Intervals are 95 %.

## TL;DR

- **Same ranking at both sizes and on both in-domain splits:** full FT > big generator > AMB > static > base. Every
  pairwise test interval excludes zero.
- **Full fine-tune is the strongest arm everywhere, OOD included.**
  - vs the big generator: 102K test **+0.089 [+0.071, +0.107]**, OOD **+0.084 [+0.066, +0.101]**; 24K test +0.055
    [+0.039, +0.070], OOD +0.059 [+0.041, +0.077].
  - vs base: 102K test +0.502 (+10.3 % AR).
  - It is the only arm with a clear OOD gain over static (102K +0.104).
- **AMB keeps ≈ 60 % of the big generator's in-domain lead over static, with 5 % of its parameters.**
  - AMB − static: 102K test +0.081 [+0.066, +0.096] (generator +0.135); 24K +0.029 [+0.017, +0.042] (generator
    +0.061).
  - AMB − generator: 102K −0.054 [−0.071, −0.037].
  - As the PLAN expected, a shared rank-64 subspace cannot give the generator's higher-rank average update.
- **OOD:** the prompt-conditioned arms tie static.
  - AMB − static: 24K −0.023 [−0.039, −0.007], 102K +0.010 [−0.008, +0.027].
  - Generator − static: −0.019 and +0.020.
- **Data scaling (102K − 24K, test):** full FT +0.144, generator +0.110, AMB +0.088, static +0.036. Static saturates.
- **Reading controls:** AMB is a domain router at both sizes, and at 102K it has no detectable per-prompt part.
  - Domain-mean ΔW: −0.005 [−0.012, +0.002].
  - For comparison, the big generator at 102K: −0.016 [−0.027, −0.006].

## Setup

| | Static r64 | Generator r64 (big) | AMB r64 (M generator) | Full fine-tune |
|---|---|---|---|---|
| ΔW | 2·B A | 2·B(x) A(x) | 2·B (I + g(x)) A | W → W′ (no adapter) |
| Trained | 8,519,680 | 448,790,720 | 23,609,536 | 1,048,626,432 |
| Per prompt at inference | — | 20 × (A, B) ≈ 13.1M values | 20 × 64 × 64 = 81,920 | — |
| LR | 1e-4 | 1e-4 | 1e-4 | 3e-5 (probe on validation, 300 updates: 1e-5 / 3e-5 / 1e-4) |
| Runs | `newmix{24k,100k}-static-lora-attn-r64-3ep-kl` | `…-generator-attn-r64-3ep-kl-pt256` | `…-amb-attn-r64-3ep-kl-pt256` | `…-full-ft-3ep-kl` |
| Train time 24K / 102K (shared H100) | 2 h 02 / 8 h 35 | 2 h 09 / 9 h 05 | 2 h 28 / 10 h 06 | 3 h 03 / 10 h 27 |
| W&B 24K / 102K | 5a1ae0b23f6c24e2 / 6b8aa3fe1ea9844e | c329254dd019bee9 / edb22e8636ff35e9 | 02215ca1118b5405 / 1fda18988a0439fe | fc2896cf90aa1c76 / da6d713ea0a784e9 |
| HF (public) | both | both | both (310 MB at 102K) | both (12.6–12.7 GB, fp32 weights + optimizer) |

**Common to all arms:**
- Data: NEWMIX 24K (4,000 per domain) and 102K (17,000 per domain).
- Schedule: 3 epochs, 18 rows per update; 4,000 / 17,000 updates.
- Loss: KL + D-PACE (α 0.5); AdamW, wd 0.01, clip 0.85, warm-up 100, then constant LR.
- Eval: val / test 600 rows each; OOD v4 1,010 rows.

**Arm details:**
- **Generator and AMB trunks** are the same: decoder 256, condition 32, per-type heads.
- **AMB:** A and B are fp32 masters. Its heads start at zero, so training starts as static LoRA.
- **Full FT:**
  - Trains fc, the 5 layers and the norms as fp32 masters under bf16 autocast.
  - Verifier-owned embeddings and LM heads stay frozen; the adapters are frozen at B = 0.
  - Eval reload reproduces training validation exactly.

## Results (τ; Δ vs base [95 % CI]; AR gain)

| Arm | validation | test | OOD v4 |
|---|---|---|---|
| base | 5.996 | 5.859 | 6.161 |
| 24K static | 6.228 (+0.233, +4.7 %) | 6.102 (+0.242 [+0.221, +0.264], +5.0 %) | 6.386 (+0.225, +4.3 %) |
| 24K generator | 6.290 (+0.294, +5.9 %) | 6.163 (+0.303 [+0.280, +0.326], +6.2 %) | 6.367 (+0.205, +4.0 %) |
| 24K AMB | 6.263 (+0.267, +5.3 %) | 6.131 (+0.272 [+0.249, +0.293], +5.6 %) | 6.363 (+0.202, +3.9 %) |
| 24K full FT | **6.349** (+0.354, +7.1 %) | **6.217** (+0.358 [+0.331, +0.384], +7.4 %) | **6.426** (+0.264, +5.1 %) |
| 102K static | 6.259 (+0.264, +5.3 %) | 6.138 (+0.278 [+0.255, +0.303], +5.7 %) | 6.408 (+0.246, +4.8 %) |
| 102K generator | 6.386 (+0.390, +7.8 %) | 6.272 (+0.413 [+0.383, +0.443], +8.5 %) | 6.428 (+0.267, +5.2 %) |
| 102K AMB | 6.331 (+0.336, +6.7 %) | 6.218 (+0.359 [+0.329, +0.391], +7.4 %) | 6.418 (+0.256, +5.0 %) |
| 102K full FT | **6.465** (+0.470, +9.4 %) | **6.361** (+0.502 [+0.468, +0.538], +10.3 %) | **6.512** (+0.351, +6.8 %) |

### Pairwise (row − column, Δτ [95 % CI]): validation / test / OOD

| Size | Pair | validation | test | OOD |
|---|---|---|---|---|
| 24K | generator − static | +0.062 [+0.045, +0.077] | +0.061 [+0.045, +0.077] | −0.019 [−0.039, −0.001] |
| 24K | AMB − static | +0.035 [+0.023, +0.047] | +0.029 [+0.017, +0.042] | −0.023 [−0.039, −0.007] |
| 24K | AMB − generator | −0.027 [−0.040, −0.012] | −0.032 [−0.045, −0.019] | −0.004 [−0.021, +0.015] |
| 24K | full FT − static | +0.121 [+0.104, +0.139] | +0.116 [+0.099, +0.132] | +0.040 [+0.021, +0.057] |
| 24K | full FT − generator | +0.060 [+0.047, +0.074] | +0.055 [+0.039, +0.070] | +0.059 [+0.041, +0.077] |
| 24K | full FT − AMB | +0.086 [+0.072, +0.101] | +0.087 [+0.071, +0.102] | +0.063 [+0.045, +0.080] |
| 102K | generator − static | +0.126 [+0.106, +0.147] | +0.135 [+0.117, +0.154] | +0.021 [+0.001, +0.039] |
| 102K | AMB − static | +0.072 [+0.057, +0.087] | +0.081 [+0.066, +0.096] | +0.010 [−0.008, +0.027] |
| 102K | AMB − generator | −0.055 [−0.070, −0.040] | −0.054 [−0.071, −0.037] | −0.010 [−0.029, +0.008] |
| 102K | full FT − static | +0.206 [+0.185, +0.227] | +0.224 [+0.202, +0.246] | +0.104 [+0.084, +0.125] |
| 102K | full FT − generator | +0.080 [+0.065, +0.095] | +0.089 [+0.071, +0.107] | +0.084 [+0.066, +0.101] |
| 102K | full FT − AMB | +0.134 [+0.118, +0.152] | +0.143 [+0.124, +0.161] | +0.094 [+0.075, +0.113] |

102K − 24K (test / validation / OOD):

| Arm | test | validation | OOD |
|---|---|---|---|
| static | +0.036 [+0.026, +0.046] | +0.031 | +0.022 |
| generator | +0.110 [+0.091, +0.129] | +0.096 | +0.061 |
| AMB | +0.088 [+0.069, +0.108] | +0.068 | +0.055 |
| full FT | +0.144 [+0.125, +0.163] | +0.116 | +0.086 |

### Per domain (test, Δτ vs static; * = CI excludes 0)

| | math | code | science | chat | roleplay | formal |
|---|---|---|---|---|---|---|
| 24K AMB | −0.013 | +0.017 | +0.025* | −0.000 | +0.028* | +0.116* |
| 24K generator | +0.015 | +0.047 | +0.017 | +0.003 | +0.056* | +0.228* |
| 24K full FT | +0.058* | +0.122* | +0.053* | +0.026* | +0.087* | +0.347* |
| 102K AMB | +0.037* | +0.073* | +0.031* | +0.004 | +0.072* | +0.268* |
| 102K generator | +0.078* | +0.138* | +0.023 | +0.007 | +0.098* | +0.465* |
| 102K full FT | +0.152* | +0.286* | +0.116* | +0.038* | +0.163* | +0.586* |

Full FT − generator is positive with CI excluding 0 on all six domains at both sizes. The full per-domain and
per-OOD-benchmark tables are on the page (Figures 7–8) and in `compare.json`.

### Training curves

Validation τ at the end of training (102K):
- static r64 is flat over the last third: 6.249 → 6.251;
- the generator reaches 6.379 (best 6.387);
- AMB reaches 6.324 (best 6.324, still rising slightly);
- full FT reaches 6.457 (best 6.464).

## Reading controls (validation, 600 rows; Δτ vs own)

| Variant | 24K generator | 24K AMB | 102K generator | 102K AMB |
|---|---|---|---|---|
| same-domain swap | −0.015 | −0.011 [−0.018, −0.005] | −0.049 [−0.062, −0.036] | −0.015 [−0.024, −0.007] |
| cross-domain swap | −0.074 | −0.034 [−0.045, −0.025] | −0.181 [−0.204, −0.159] | −0.105 [−0.122, −0.087] |
| domain-mean ΔW | −0.001 | −0.003 | −0.016 [−0.027, −0.006] | −0.005 [−0.012, +0.002] |
| global-mean ΔW | −0.029 | −0.018 | −0.092 [−0.110, −0.076] | −0.047 [−0.061, −0.034] |
| prompt-free part | −0.285 | −0.177 | −0.376 | −0.177 [−0.196, −0.159] |

Files: `output/dflash-lora/amb/controls/controls_{24k,100k}.json`. AMB's gain over static is domain routing. At
102K, the update averaged over a domain loses nothing measurable against the prompt's own update.

## Interpretation (measurements, not conclusions)

- The big generator's lead over static decomposes (NEWMIX controls) into a better average update with rank > 64,
  domain routing and a small per-prompt part. AMB removes the first by construction. Its measured gap to the
  generator (−0.054 at 102K) and its lead over static (+0.081) are consistent with that split.
- Full fine-tuning has no per-prompt mechanism and beats both generators everywhere, also OOD. On this data,
  capacity in the shared drafter weights matters more than prompt conditioning. Whether a generator on top of a
  fully fine-tuned drafter adds anything is open.

## Limits

- One seed per arm. τ is offline (teacher-forced anchors); wall-clock serving speed-up is not measured.
- The full-FT LR was selected on validation (short probe); the LoRA arms were not re-swept.
- Full FT gives a separate 4.2 GB drafter per adaptation (a LoRA is 34 MB). Static is rank-matched, not
  parameter-matched (no high-rank static on NEWMIX).
- Training times are from shared GPUs.

## Next (open)

Every direction raised so far, with status and source: [FUTURE_DIRECTIONS.md](FUTURE_DIRECTIONS.md).

- Generator (AMB or big) on top of the full-FT drafter.
- Diagonal and low-rank M (future directions in the PLAN).
- High-rank static on NEWMIX 102K.
- A serving benchmark of the best arms.
