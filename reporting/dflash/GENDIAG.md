# GENDIAG: what happens inside the LoRA generator

- **Status:** done (2026-11-17 18:40). 10 instrumented trainings plus analyses of 11 earlier checkpoints. One seed per arm.
- **Requested by the user (2026-11-16):**
  - analyse what happens inside the generator during training: does it learn per-prompt adaptation, do gradients die, does it collapse;
  - compare shared and per-module heads;
  - test whether size changes the picture;
  - test whether a parameter budget dominated by the output heads hurts;
  - end with a visual page.
- **Plan:** [experiment_suggestions/collapse_diagnostics_plan_2026-11-16.md](experiment_suggestions/collapse_diagnostics_plan_2026-11-16.md). It adapts the "generator that won't read" controls of an external KV-cache LoRA-generator study (zeroKV).
- **Status, resume steps and run list:** `dflash_port/GENDIAG_STATUS.md`. **Log:** `dflash_port/RUNLOG.md` (2026-11-16 / 17).
- **Results page (with diagrams of every variant, causes and recommendations):** https://claude.ai/artifact/FNQ2xY7YWm7KBJUJ9VJEUo ("Inside the LoRA Generator"; private until shared; rebuilt by `scripts/dflash_port/gendiag/build_page.py`).

## TL;DR

Measurements first; interpretation is marked. τ = offline teacher-forced accepted length (category mean). Δτ is a paired difference with a 95% bootstrap CI over rows.

1. **The generators do not read the prompt.**
   - The ABL24K shared-head (0.23B) and per-module (1.1B) generators score the same with the row's own LoRA as with:
     - a same-category row's LoRA: −0.002 [−0.010, +0.005] / +0.001 [−0.007, +0.008];
     - one average LoRA for every row: +0.003 / −0.001;
     - the decoder fed the average input: −0.000 / +0.001.
   - **A twin trained with no input at all** (same parameterization, constant input) matches them: twin − generator on test +0.003 [−0.008, +0.013] (shared heads). The per-module twin is likewise n.s.
   - The twins beat static r32 by the same +0.024 τ as the generators. *Interpretation: the generator's whole gain over static r32 comes from how it parameterizes one fixed LoRA, not from per-prompt adaptation.* Static r512 still beats both by +0.020 τ.
   - **Only when the shared route is weakened does some reading appear.** Centred heads: own beats a same-category swap by +0.011 [+0.003, +0.019] and the average LoRA by +0.020. Shared-head fp32: own beats the average LoRA by +0.012. Neither is better in total τ than the plain bf16 generator (centred −0.015 on test), so the reading only offsets what the shared part loses.
2. **The per-row part is memorization at small data, and neutral or over-scaled at large data.**

   | Generator | Validation: own − average LoRA | Training rows: own − average LoRA |
   |---|---|---|
   | 4K (2.2B) | average LoRA wins by **+0.103 τ** [+0.079, +0.131] | own wins by +0.224 |
   | 24K | ≈ 0 | own wins by +0.017 / +0.027 |
   | 100K | own beats a same-category swap by 0.012 [0.001, 0.023] | — |

   At 100K, halving the per-row part still helps (+0.009). The 100K run is the only one with a resolvable row-level effect.
3. **There is little per-row signal to learn.**
   - At the generator's mean LoRA, only 0.6–1.4% of each row's gradient energy reproduces across two halves of the same row. Almost all of it is within-category; category-level structure is 0.03%.
   - The generated deviations follow that signal only weakly. First-order, own − same-category donor = +0.0012 ± 0.0009 (shared heads) and +0.003 ± 0.002 (100K).
4. **Gradients do not die in the trunk, but most trunk updates are lost to bf16.**
   - Head weights start at zero, so at update 1 only the B head gets gradient; the trunk gets exactly 0.
   - The trunk's share of the gradient then rises: 0.09 at update 200, 0.27 at 400, 0.54 / 0.76 at the end (shared / per-module).
   - In every optimizer step, **73–92% of trunk parameters with a nonzero gradient do not change**: the pure-bf16 generator (no fp32 master weights) rounds the Adam step away. Late in training the same happens to ≈ 36–40% of head-weight updates.
   - **fp32 probes:** with an fp32 generator nothing is swallowed and z spreads 2–5× more between rows, but τ is equal or lower: shared heads −0.006 val / −0.003 test (n.s.); per-module −0.008 / **−0.024** [−0.036, −0.012]. *bf16 rounding is not what limits the generator; it damped per-row variation that does not help.*
5. **No collapse in the zeroKV sense; the variation shrinks at the heads and stays unused.**
   - The between-row spread of the condition z (0.26–0.45) is larger than that of the input summary (0.28). It drops to 0.04–0.08 only at the head outputs, where the shared part dominates (B: per-row / shared = 0.21–0.27).
   - Dynamism grows steadily through training: dyn_ratio 0 → 0.11, cross-row cosine 1 → 0.86. Meanwhile validation is flat after update 1,000.
   - At no snapshot (updates 50–2,000) does the own LoRA beat a swap or the average LoRA.
6. **Head-dominated budget.**
   - 95–99.5% of generator parameters are head weights.
   - **The shared part of every factor lives in the head weights, not the biases.** Biases alone give base τ (−0.19). At the end, the B head's shared part is 30.4 (norm) against a bias norm of 5.6.
   - *Interpretation: the heads act as a large static LoRA parameterization (rank-32 factors produced by a 256-wide linear map of a nearly constant vector). This is the "generator trains like a high-LR static LoRA" effect seen in ABL24K, measured here directly.*
   - **Centred-head probe:** with the shared part forced into the biases, the LoRAs become strongly prompt-specific (dyn_ratio 0.37, cosine 0.51), and τ is equal or lower (test −0.015 vs pt256).
7. **Shared vs per-module heads.** Same behaviour on every test: same τ (per-module − shared +0.001 val, +0.010 test, n.s.), same reading controls, same twins, same dynamics. The per-module trunk receives a larger gradient share (0.76 vs 0.54).
8. **Size.**
   - Existing generators of 0.23–2.2B and ranks 32–512 all show own ≈ swap ≈ average on validation.
   - Higher-rank generators are more constant (r512: cross-row cosine 0.98).
   - **Size sweep:** pt64 66M (− pt256: +0.002 val / −0.003 test), pm64 0.29B (+0.002 / +0.006), pt1024 0.89B (−0.000 / **−0.021** [−0.034, −0.007]). None reads its prompt (own − same-category swap within ±0.005).

## Setup

| | |
|---|---|
| Drafter / target | `z-lab/Qwen3-8B-DFlash-b16@9b41424b` / Qwen3-8B |
| Data | ABL24K: 24K mixed rows (6K per category), 2 epochs = 2,667 updates, KL + D-PACE, AdamW 1e-4, q/k/v/o of all 5 layers, rank 32, coefficient 2, seed 42 |
| Evaluation | 500 validation rows, 500 test rows (as ABL24K); offline, greedy, teacher-forced; per-row records |
| Generator | summary (last prompt token, 5 aux layers × 4096) → encoder (20,481 → 512 → 128, LN) → condition z (32) → decoder (descriptor 96 → 256 + 2 residual blocks) → per-module or per-type A/B heads (Linear 256 → r·in, 256 → out·r). Head weights start at 0, A bias Kaiming, B bias 0 |

### Instrumented training runs (tier `gendiag`)

Same recipe as ABL24K, trained with `GENDIAG_DIR` set (observation only). The instrumented pt256 / pm256 reproduce the ABL24K τ exactly: val 7.4221 / 7.4233, test 7.4619 / 7.4716.

| Name | What | Params | val τ | test τ |
|---|---|---|---|---|
| pt256 | heads shared across layers, decoder 256 | 0.23B | 7.4221 | 7.4619 |
| pm256 | per-module heads, decoder 256 | 1.11B | 7.4233 | 7.4716 |
| pt256-twin | pt256 with a constant input (`input_mode: constant`) | 0.23B | 7.4220 | 7.4645 |
| pm256-twin | pm256 with a constant input | 1.11B | 7.4219 | 7.4638 |
| pt256-fp32 | pt256 with an fp32 generator (params, grads, Adam states) | 0.23B | 7.4157 | 7.4588 |
| pm256-fp32 | pm256 with an fp32 generator | 1.11B | 7.4154 | 7.4478 |
| pt256-fp32-centred | fp32 + centred heads (`head_centering: true`) | 0.23B | 7.4188 | 7.4466 |
| pm64 | per-module heads, decoder 64 | 0.29B | 7.4242 | 7.4676 |
| pt64 | shared heads, decoder 64 | 66M | 7.4242 | 7.4587 |
| pt1024 | shared heads, decoder 1024 | 0.89B | 7.4217 | 7.4411 |

References (ABL24K, 2 epochs): static r32 7.398 / 7.436; static r512 7.441 / 7.482.

## Methods

**Training-time diagnostics** (`src/speculators/generator/diagnostics.py`, every 20 updates and updates 1–10). They change nothing that training computes; checked by test and by the exact τ reproduction.
- Per-parameter-group pre-clip gradient: RMS, share of ‖g‖².
- Per group, the actual optimizer step: norm, and the share of elements with a nonzero gradient that did not change (**bf16-swallowed**).
- Movement from init.
- The gradient reaching z: share common to all 18 cohorts of the update.
- A fixed probe of 64 training + 64 validation rows through the generator:
  - between-row spread (var / ‖mean‖²), participation ratio and η² at every stage (summary → encoder hidden → encoder out → condition hidden → z → decoder → A, B);
  - the head output split into the shared part (head at the mean decoder output) and the per-row part, and the bias norm;
  - the D13 ΔW geometry.
- Generator snapshots at 13 updates.

**Reading controls** (`scripts/dflash_port/gendiag/controls.py`). Per evaluated row, with that row's batch and validation anchors, the variants below.
- Low-rank variants, compared with the production own LoRA:
  - own;
  - base;
  - a same-category row's LoRA;
  - another category's;
  - the decoder fed z̄;
  - the heads fed the mean decoder output;
  - biases only.
- Dense variants (ΔW applied exactly as A = I, B = ΔW/s), compared with own through the same path:
  - the average ΔW over the evaluated rows;
  - the category average;
  - ΔW̄ + c(ΔW_i − ΔW̄) for c = −1, 0.5, 1.5, 2;
  - ΔW̄ plus the top-k principal directions of the deviations (k = 1–16).
- Validation rows: 500, or 200 for rank ≥ 128. Training rows: 200, quick set.

**Gradient budget and direction** (`direction.py`, 200 validation rows):
- At ΔW̄ (or 0), the loss gradient w.r.t. every adapted ΔW is taken from the first and from the second half of the row's response tokens.
- The shared, between-category, within-category reproducible and noise energy are read off the split-half inner products.
- First-order gain of the own deviation vs 8 same-category and 8 other-category donors' deviations.

**Internals** (`internals.py`): the probe on 32 rows per category, gradient per parameter group over 32 training rows, head spectra.

## Results

### 1. Reading controls

Validation, Δτ vs own (negative = the control is worse):

| Generator | same-cat. swap | other-cat. swap | average LoRA | category average | z̄ | biases only | per-row × 0.5 | per-row × −1 |
|---|---|---|---|---|---|---|---|---|
| ABL24K shared heads, 0.23B (500) | −0.002 [−0.010, +0.005] | −0.022 | +0.003 [−0.006, +0.012] | −0.003 | −0.000 | −0.191 | **+0.008** [+0.001, +0.015] | −0.024 |
| ABL24K per-module, 1.1B (500) | +0.001 | −0.012 | −0.001 | +0.003 | +0.001 | −0.189 | −0.000 | −0.022 |
| MIX24K per-module, 3 ep (500) | −0.002 | −0.023 | +0.004 | +0.002 | +0.000 | −0.185 | **+0.008** [+0.001, +0.016] | −0.052 |
| MIX100K shared heads, r64 (500) | **−0.012** [−0.023, −0.001] | −0.044 | −0.010 [−0.022, +0.001] | −0.007 | −0.006 | −0.229 | **+0.009** [+0.000, +0.017] | −0.077 |
| M0 4K per-module, 2.2B (200) | +0.007 | +0.004 | **+0.103** [+0.079, +0.131] | +0.032 | +0.109 | −0.011 | +0.087 | −0.010 |
| ABL24K shared, r64 (500) | +0.001 | −0.004 | +0.009 [+0.000, +0.019] | +0.002 | +0.009 | −0.185 | +0.005 | −0.009 |
| ABL24K shared, r128 (200) | −0.001 | −0.007 | +0.003 | +0.005 | −0.006 | −0.166 | +0.007 | −0.005 |
| ABL24K shared, r512 (200) | +0.001 | +0.006 | +0.004 | +0.002 | +0.005 | −0.122 | +0.006 | +0.001 |
| ABL24K hybrid, r512 (200) | +0.006 | +0.004 | +0.005 | −0.001 | +0.010 | −0.055 | +0.005 | +0.008 |
| gendiag pt256-fp32 (500) | −0.002 | −0.011 | **−0.012** [−0.021, −0.002] | | −0.005 | −0.180 | −0.002 | −0.032 |
| gendiag pm256-fp32 (500) | +0.001 | −0.011 | −0.001 | | +0.006 | −0.160 | **+0.010** [+0.003, +0.017] | −0.039 |
| gendiag pt256-fp32-centred (500) | **−0.011** [−0.019, −0.003] | −0.062 | **−0.020** [−0.032, −0.008] | | −0.136 | −0.152 | −0.004 | −0.136 |
| gendiag pm64, 0.29B (500) | −0.003 | −0.012 | +0.007 | | +0.001 | −0.188 | +0.004 | −0.014 |
| gendiag pt64, 66M (500) | −0.001 | −0.005 | −0.001 | | +0.001 | −0.192 | −0.000 | −0.016 |
| gendiag pt1024, 0.89B (500) | −0.005 | −0.029 | −0.004 | | −0.010 | −0.193 | +0.002 | −0.041 |

(For centred heads, z̄ gives the bias-only factors by construction, hence −0.136.) Direction test, own − same-category donor (× 10⁻³): fp32 +2.4 ± 1.7 (both), centred +3.2 ± 1.5, pm64 +1.1 ± 1.0, pt64 +0.7 ± 0.5, pt1024 +1.2 ± 0.9; reproducible row-specific gradient 1.2–1.5% in all.

Training rows (200), Δτ vs own:

| Generator | same-cat. swap | average LoRA | z̄ |
|---|---|---|---|
| M0 4K | −0.105 | −0.224 | −0.255 |
| ABL24K per-module | −0.017 | −0.027 | −0.025 |
| ABL24K shared heads | −0.011 | −0.017 | −0.031 |

Twins (no input), τ val / test: shared 7.4220 / 7.4645 vs generator 7.4221 / 7.4619; per-module 7.4219 / 7.4638 vs 7.4233 / 7.4716. Twin − shared generator: val −0.0002 [−0.010, +0.011], test +0.003 [−0.008, +0.013].

Snapshots (pt256, pm256; 200 validation rows):
- At updates 50 / 200 / 700 / 1333 / 2000, own − same-category swap and own − average LoRA are within ±0.007 τ, every CI including 0.
- Over the same updates own τ rises 7.25 → 7.38.
- Biases-only goes from −0.06 to −0.19: the shared part moves into the head weights as training proceeds.

PCA of the per-row deviations: 4 directions hold 98% (shared heads) / 99% (per-module) of their variance; keeping 1–16 of them changes τ by < 0.004 (n.s.).

### 2. Per-row signal

| Point | shared | category-level | row-specific, reproducible | not reproducible |
|---|---|---|---|---|
| Base drafter (ΔW = 0) | 0.70% | 0.21% | 2.65% | 96.4% |
| ABL24K shared heads (at ΔW̄) | 0.02% | 0.03% | 1.13% | 98.8% |
| MIX100K r64 | 0.04% | 0.03% | 1.24% | 98.7% |
| M0 4K | 0.06% | 0.04% | 0.60% | 99.3% |
| r128 / r512 / hybrid | 0.02–0.03% | 0.03% | 1.19–1.37% | 98.6–98.8% |

Shares of per-row gradient energy (split-half). First-order gain of the own deviation − a same-category donor's (× 10⁻³, ± 95%):

| Generator | own − same-category donor |
|---|---|
| shared heads | +1.2 ± 0.9 |
| 100K | +3.0 ± 1.9 |
| r64 | +0.8 ± 0.9 |
| r128 | +0.1 ± 0.9 |
| r512 | +0.2 ± 0.4 |
| hybrid | −0.1 ± 0.5 |
| 4K | −1.5 ± 3.5 |

### 3. Training dynamics (pt256 / pm256)

| Update | 1 | 40 | 200 | 400 | 1000 | 2000 | 2667 |
|---|---|---|---|---|---|---|---|
| trunk share of ‖g‖² | 0 / 0 | 0.003 / 0.006 | 0.09 / 0.20 | 0.27 / 0.50 | 0.38 / 0.61 | 0.53 / 0.70 | 0.54 / 0.76 |
| bf16-swallowed, encoder L1 | – | 0.62 / 0.55 | 0.68 / 0.73 | 0.77 / 0.75 | 0.83 / 0.84 | 0.81 / 0.85 | 0.73 / 0.72 |
| bf16-swallowed, decoder blocks | – | 0.91 / 0.89 | 0.76 / 0.76 | 0.86 / 0.83 | 0.90 / 0.88 | 0.91 / 0.91 | 0.91 / 0.92 |
| bf16-swallowed, B head weights | – | 0.02 / 0.02 | 0.10 / 0.16 | 0.18 / 0.24 | 0.29 / 0.34 | 0.37 / 0.42 | 0.36 / 0.40 |
| spread of z | 0.15 | 0.05 | 0.04 / 0.01 | 0.08 / 0.03 | 0.15 / 0.12 | 0.36 / 0.19 | 0.44 / 0.26 |
| B: per-row / shared | 0.008 | 0.009 | 0.04 / 0.01 | 0.07 / 0.03 | 0.12 / 0.10 | 0.21 / 0.17 | 0.28 / 0.22 |
| dyn_ratio of ΔW | 0.0001 | 0.0002 | 0.003 / 0.0005 | 0.008 / 0.003 | 0.024 / 0.020 | 0.067 / 0.058 | 0.112 / 0.088 |
| validation full_acc | | | | | 0.5338 / 0.5336 | 0.5339 / 0.5337 | 0.5345 / 0.5347 |

Training-row and validation-row dyn_ratio track each other (0.1145 vs 0.1120 at the end, shared heads).

### 4. End-of-training pipeline (validation probe)

| Generator | input | encoder out | z | decoder out | A | B | B per-row / shared |
|---|---|---|---|---|---|---|---|
| shared heads 0.23B | 0.28 | 0.38 | 0.45 | 0.28 | 0.060 | 0.075 | 0.27 |
| per-module 1.1B | 0.28 | 0.19 | 0.26 | 0.21 | 0.042 | 0.044 | 0.21 |
| 100K r64 | 0.29 | 0.51 | 0.37 | 0.55 | 0.14 | 0.17 | 0.41 |
| 4K 2.2B | 0.29 | 0.73 | 1.15 | 0.53 | 0.18 | 0.19 | 0.44 |

Between-row spread is var / ‖mean‖². Gradient share at the end (32 training rows, eval mode): decoder 65–87%, encoder + condition 7–8%, heads 3–27%.

### 5. fp32 and centred heads

| Update (shared / per-module) | 200 | 1000 | end |
|---|---|---|---|
| bf16: swallowed, encoder L1 | 0.68 / 0.73 | 0.83 / 0.84 | 0.73 / 0.72 |
| fp32: swallowed, encoder L1 | 0 / 0 | 0 / 0 | 0 / 0 |
| bf16: encoder L1 moved (relative to init) | 0.23 / 0.25 | 0.47 / 0.48 | 0.76 / 0.74 |
| fp32: encoder L1 moved | 0.22 / 0.21 | 0.49 / 0.48 | 0.86 / 0.84 |
| bf16: spread of z | 0.04 / 0.01 | 0.15 / 0.12 | 0.44 / 0.26 |
| fp32: spread of z | 0.18 / 0.12 | 0.84 / 0.47 | 0.86 / 1.33 |
| bf16 / fp32: dyn_ratio | 0.003 / 0.004 · 0.0005 / 0.002 | 0.024 / 0.041 · 0.020 / 0.023 | 0.112 / 0.139 · 0.088 / 0.140 |

τ, fp32 − bf16:

| | validation | test |
|---|---|---|
| shared heads | −0.006 [−0.018, +0.004] | −0.003 [−0.013, +0.007] |
| per-module | −0.008 [−0.019, +0.003] | −0.024 [−0.036, −0.012] |

**Centred heads** (fp32; the head weights see only the per-row deviation of the decoder output, so the shared part must sit in the biases):
- τ val 7.4188 / test 7.4466. vs bf16 pt256: −0.003 [−0.016, +0.009] / **−0.015** [−0.027, −0.003]. vs pt256-fp32: +0.003 / −0.012 [−0.024, +0.000].
- Its LoRAs are by far the most prompt-specific: dyn_ratio 0.365, cross-row cosine 0.51 (pt256: 0.107 / 0.87).
- *Interpretation: separating the shared part into the biases does free the head weights for per-row variation, and the generator uses that freedom. The variation still does not help; it costs τ on test.*

### 6. Size and head sharing

| Run | Params | val τ | test τ | test Δτ vs pt256 | own − same-cat. swap | dyn_ratio |
|---|---|---|---|---|---|---|
| pt64 (shared, decoder 64) | 66M | 7.4242 | 7.4587 | −0.003 [−0.015, +0.009] | +0.001 | 0.061 |
| pt256 (shared, decoder 256) | 0.23B | 7.4221 | 7.4619 | ref. | +0.002 | 0.107 |
| pt1024 (shared, decoder 1024) | 0.89B | 7.4217 | 7.4411 | **−0.021** [−0.034, −0.007] | +0.005 | 0.127 |
| pm64 (per-module, decoder 64) | 0.29B | 7.4242 | 7.4676 | +0.006 [−0.005, +0.017] | +0.003 | 0.055 |
| pm256 (per-module, decoder 256) | 1.11B | 7.4233 | 7.4716 | +0.010 [−0.001, +0.022] | −0.001 | 0.081 |

Larger heads give more prompt-specific LoRAs (dyn_ratio 0.06 → 0.13) and no gain; the largest is worse on test.

## Interpretation and open questions

Interpretation, not measured directly:
- **What the generator learns is a static LoRA in a different parameterization.** The constant-input twin removes any doubt for 24K: it reaches the same τ without seeing a single prompt. This parameterization beats a plain rank-32 static LoRA (+0.024 τ) but loses to a rank-512 static (−0.020), consistent with ABL24K's "extra parameters help more as static rank".
- **The prompt summary carries little that the drafter can use beyond its own context.** The reproducible per-row gradient is ≈ 1% of the gradient energy (ANALYSIS24K: the drafter already reads the prompt directly). With that little signal and much noise, the per-row channel fits training rows (4K strongly, 24K slightly) instead of generalizable structure.
- **Do gradients die?** Not structurally after the first few hundred updates: the trunk gets most of the gradient late in training. But bf16 rounding discards most trunk updates in every step, which slows and biases what the content path can learn. The fp32 probes test whether this matters.
- **Collapse.** Unlike zeroKV (memories equal to 10⁻⁶), the generator's per-row variation is alive at every stage. It is category-structured (η² ≈ 0.7, 4 principal directions), small relative to the shared part, and not useful.

Open:
- does a per-row oracle LoRA (fitted on half a response) have headroom on unseen tokens at all;
- a positive control (the plan's ladder F0–F2): a task where per-prompt adaptation provably helps, to separate "nothing to learn here" from "cannot learn".

## Limits

- One seed per arm.
- Controls on 200–500 rows: paired CIs ≈ ±0.008–0.010 τ.
- Offline, teacher-forced τ; no serving measurement.
- The twins were retrained after a container restart; the first, partially trained copies are kept in `/workspace/yusuf/runs/dflash/gendiag/_restarted_20261117/`.
- First-order direction tests are local (at ΔW̄).

## Artifacts

- **Runs:** `/workspace/yusuf/runs/dflash/gendiag/<run>/` (provenance as usual).
- **Diagnostics:** `…/gendiag/diag/<name>/diag.jsonl`, snapshots.
- **Analyses:** `…/gendiag/{controls,direction,internals,snapshots}/`.
- **Recipes:** `examples/dflash-lora/gendiag/`, matrices `matrices/gendiag_*.yaml`.
- **W&B:** project `dyn-spec-dflash-v1`, runs `dflash-gendiag-*`.
- **Code:** see `dflash_port/GENDIAG_STATUS.md`.
