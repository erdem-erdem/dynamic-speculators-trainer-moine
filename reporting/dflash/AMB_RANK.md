# AMB core generator: rank sweep r4–r1024 on NEWMIX 100K (3 epochs)

- **Status:**
  - All 8 ranks are trained and evaluated (validation, test, OOD v4); reading controls, posthoc dynamics, GENDIAG and best-validation evals are done.
  - All 8 are on HF (private), analysis records included.
  - Lanes launched 2026-12-01 12:19 UTC; the last (r1024) finished 2026-12-02 02:21; analysis done 03:13.
  - One seed per rank.
- **Requested by the user (2026-12-01):**
  - Train the AMB core generator (ΔW = (α/r)·B·M(x)·A, per-type heads) at r ∈ {4, 8, 16, 32, 128, 256, 512, 1024}, one per H100, on NEWMIX 100K for 17,000 updates with α/r = 2.
  - Copy `newmix/amb_r64_100k.yaml` and `newmix/training_recipe_kl_r64.yaml`.
  - Evaluate train → eval → test → OOD v4, plus GENDIAG during training, reading controls and "where the learning went" afterwards.
  - Paired CIs vs AMB r64 and static r64.
  - One table and one plot of quality vs rank.
- **Not run:**
  - **r2048:** removed by the user before launch.
  - **r64:** the existing reference (`reporting/dflash/AMB.md`); not rerun. Its posthoc analysis was run here so it can be compared.
- **Comparison page:** https://claude.ai/artifact/E1JJncCzaN1juggdxmj81r (private until shared).
  - Source `reporting/dflash/pages/amb_rank/template.html`.
  - Built by `scripts/dflash_port/amb_rank/build_page.py` from the aggregate.
- **Plot:** `reporting/dflash/pages/amb_rank/quality_vs_rank.png` (log₂ r; AMB r64 and static r64 marked; copy of the git-ignored `output/dflash-lora/amb_rank/quality_vs_rank.png`).
- **Working record:** `dflash_port/amb_rank/` (PLAN, PROGRESS, TODO).
- **Numbers:**
  - Source: `output/dflash-lora/amb_rank/aggregate.json` / `aggregate.md` (`scripts/dflash_port/amb_rank/aggregate.py`).
  - Intervals: 10,000-resample paired bootstrap, stratified by domain; the same definition as `compare_arms.py`, macro over the 6 domains (OOD: the 12 benchmarks).
  - τ = accepted length per 16-token block, incl. the bonus token. Intervals are 95 %.

## TL;DR

- **Quality rises with rank up to r256–r512 and then stops.**
  - Test τ: r4 6.123 → r64 6.218 → r256 6.264 → r512 6.272 → r1024 6.272.
  - Each doubling from r4 to r256 adds +0.016 to +0.029 test τ, every interval above zero.
  - r256 → r512: +0.009 [−0.005, +0.022] (validation +0.018 [+0.007, +0.029]).
  - r512 → r1024: +0.000 [−0.014, +0.013].
- **vs the references (test):**
  - r512 − AMB r64: +0.054 [+0.037, +0.070].
  - r512 − static r64: +0.135 [+0.116, +0.154]. That is the same size as the big generator's 102K margin over static in AMB.md (+0.135). Those are different runs, not a paired test.
  - r4 is below static (−0.015 [−0.028, −0.002]); r8 ties it.
- **OOD v4:**
  - The gap over static is above zero at r128 / r256 / r512: +0.022 / +0.025 / +0.030, lowest bound +0.003.
  - It is not above zero at r1024 (+0.016 [−0.005, +0.038]) or at r64 (+0.010).
- **Where the learning went (measurements):**
  - The static part (A, B, head biases) carries 98 % (r4) → 83 % (r1024) of the along-path loss drop. The writing heads take 0.8 % → 15.6 %; reading and trunk ≤ 1.2 % each.
  - The prompt-dependent part stays low-dimensional (participation ratio ≤ 2.8 of 256) and domain-level: replacing a row's condition with its domain centroid costs ≤ 0.008 τ at every rank.
  - Prompt dependence ρ peaks at r128–r256 (≈ 0.44) and falls at r1024 (0.26).
- **Cost:**
  - r4–r256 train in 10.6–10.9 h, the same as r64 (10.55 h).
  - r512 takes 11.6 h (+10 %); r1024 takes 13.6 h (+29 %) with 46.5 GiB peak GPU memory (r64 17.3).
  - All 8 shared one node.

## Setup

| | r4 | r8 | r16 | r32 | r64 (ref.) | r128 | r256 | r512 | r1024 |
|---|---|---|---|---|---|---|---|---|---|
| α | 8 | 16 | 32 | 64 | 128 | 256 | 512 | 1024 | 2048 |
| M heads (4·257·r²) | 16K | 66K | 263K | 1.1M | 4.2M | 16.8M | 67.4M | 269.5M | 1,077.9M |
| A, B (133,120·r) | 0.53M | 1.06M | 2.13M | 4.26M | 8.52M | 17.0M | 34.1M | 68.2M | 136.3M |
| Trainable total | 11.4M | 12.0M | 13.3M | 16.2M | 23.6M | 44.8M | 112.3M | 348.5M | 1,225.1M |
| Prompt-dependent values (20·r²) | 320 | 1,280 | 5,120 | 20,480 | 81,920 | 327,680 | 1.31M | 5.24M | 20.97M |
| W&B run | 84c9f109f91b6864 | dc333f6beca775f2 | b6954adb78cb75cd | 3f5891c8af6f47eb | 1fda18988a0439fe | eee19883b2c84aad | 673a0b00152087ad | 91dddc87bcddbe80 | 2d53e8f2c4929736 |

- **Runs:**
  - Run names: `newmix100k-amb-attn-r<r>-3ep-kl-pt256` under `/workspace/yusuf/runs/dflash/newmix100k/`.
  - HF: `erdem-erdem/dyn-spec-dflash-newmix100k-amb-attn-r<r>-3ep-kl-pt256` (private). Provenance plus `analysis/`: GENDIAG `diag.jsonl`, reading controls, posthoc dynamics, best-validation records.
  - W&B: yusuf-erd-erdem-y-ld-z-technical-university / dyn-spec-dflash-v1, prefix `dflash-`.
- **Recipes:**
  - Files: `examples/dflash-lora/amb_rank/amb_r<r>_100k.yaml` and `training_recipe_kl_r<r>.yaml`.
  - Differences from the r64 reference:
    - **Allowed by the brief:** name, repo_id, training_recipe path, lora rank / alpha.
    - **One documented addition:** `ram_cache_gib: 72` (r64 used 120). This is the host-RAM decode cache: 8 parallel runs share a 1 TiB cgroup (smoke anon peak 779 GiB). It changes caching only, not data, order or math.
- **Common to all ranks** (copied from AMB r64):
  - q/k/v/o of the drafter's 5 layers.
  - KL + D-PACE (α 0.5); AdamW, lr 1e-4 constant after 100 warm-up steps, wd 0.01, clip 0.85.
  - 18 single-row episodes per update, 17,000 updates (3 epochs of NEWMIX 100K); validation every 500 updates on 600 rows.
- **Instrumentation added for this sweep** (`dflash_port/amb_rank/PLAN.md`):
  - GENDIAG ΔW probe every 250 updates on 96 fixed validation prompts, computed from r×r Grams so r512/r1024 fit.
  - Trajectory windows every 250 updates: per role group, in-batch / next-batch first-order loss change, relative step and parameter norm.
  - Generator snapshots at every validation point.
  - At r512/r1024 the static A is shared on the host for eval similarity, controls and posthoc. Checked on the r1024 smoke: eval reproduced 0.44830 vs 0.44829.
- **Role groups:**
  - reading = enc1, enc2, enc_ln, cond1, cond2;
  - trunk = emb, dec_in, dec_res;
  - writing = headM_w;
  - static = headM_b, core_A, core_B.

## Results (τ; Δ [95 % CI])

| arm | val τ | test τ | OOD τ | Δτ test vs AMB r64 | Δτ test vs static r64 | Δτ OOD vs static r64 | best val full_acc (update) | final val full_acc |
|---|---|---|---|---|---|---|---|---|
| AMB r4 | 6.253 | 6.123 | 6.382 | −0.096 [−0.115, −0.078] | −0.015 [−0.028, −0.002] | −0.026 [−0.039, −0.013] | 0.4571 (16,500) | 0.4570 |
| AMB r8 | 6.260 | 6.146 | 6.401 | −0.073 [−0.092, −0.055] | +0.008 [−0.005, +0.021] | −0.007 [−0.020, +0.006] | 0.4582 (15,000) | 0.4579 |
| AMB r16 | 6.289 | 6.174 | 6.402 | −0.045 [−0.063, −0.028] | +0.036 [+0.021, +0.050] | −0.006 [−0.020, +0.009] | 0.4592 (17,000) | 0.4592 |
| AMB r32 | 6.308 | 6.189 | 6.416 | −0.029 [−0.045, −0.014] | +0.052 [+0.037, +0.067] | +0.009 [−0.005, +0.023] | 0.4605 (17,000) | 0.4605 |
| **AMB r64 (ref.)** | 6.331 | 6.218 | 6.418 | – | +0.081 [+0.066, +0.096] | +0.010 [−0.007, +0.027] | 0.4614 (15,500) | 0.4611 |
| AMB r128 | 6.348 | 6.237 | 6.429 | +0.018 [+0.007, +0.030] | +0.099 [+0.084, +0.115] | +0.022 [+0.003, +0.039] | 0.4626 (16,500) | 0.4623 |
| AMB r256 | 6.371 | 6.264 | 6.432 | +0.045 [+0.032, +0.058] | +0.126 [+0.109, +0.144] | +0.025 [+0.005, +0.043] | 0.4639 (16,500) | 0.4637 |
| AMB r512 | 6.388 | 6.272 | 6.438 | +0.054 [+0.037, +0.070] | +0.135 [+0.116, +0.154] | +0.030 [+0.010, +0.050] | 0.4650 (16,500) | 0.4648 |
| AMB r1024 | 6.384 | 6.272 | 6.424 | +0.054 [+0.038, +0.070] | +0.135 [+0.114, +0.155] | +0.016 [−0.005, +0.038] | 0.4644 (14,500) | 0.4639 |
| static r64 | 6.259 | 6.138 | 6.408 | −0.081 [−0.096, −0.066] | – | – | 0.4574 (16,000) | 0.4573 |

The validation and OOD Δs vs AMB r64 are in `aggregate.json` and on the page (split tabs).

### Each rank vs the next lower one (Δτ [95 % CI])

| step | validation | test | OOD |
|---|---|---|---|
| r8 − r4 | +0.008 [−0.003, +0.018] | +0.023 [+0.012, +0.034] | +0.019 [+0.005, +0.034] |
| r16 − r8 | +0.029 [+0.019, +0.040] | +0.028 [+0.016, +0.040] | +0.001 [−0.013, +0.016] |
| r32 − r16 | +0.019 [+0.007, +0.031] | +0.016 [+0.005, +0.027] | +0.014 [+0.001, +0.028] |
| r64 − r32 | +0.023 [+0.011, +0.034] | +0.029 [+0.014, +0.045] | +0.001 [−0.014, +0.017] |
| r128 − r64 | +0.017 [+0.005, +0.029] | +0.018 [+0.007, +0.030] | +0.012 [−0.004, +0.027] |
| r256 − r128 | +0.022 [+0.010, +0.035] | +0.027 [+0.016, +0.038] | +0.003 [−0.013, +0.019] |
| r512 − r256 | +0.018 [+0.007, +0.029] | +0.009 [−0.005, +0.022] | +0.006 [−0.010, +0.022] |
| r1024 − r512 | −0.004 [−0.017, +0.009] | +0.000 [−0.014, +0.013] | −0.014 [−0.031, +0.002] |

### Best-validation vs final checkpoint

- **When it differs:** best validation is the max validation full-sequence acceptance over the 35 validation points. It differs from the final update for r4 (16,500), r8 (15,000), r128, r256, r512 (16,500) and r1024 (14,500).
- **Evaluation route:** those GENDIAG snapshots were evaluated on test and OOD (`scripts/dflash_port/amb_rank/bestval_eval.sh`, pseudo run via `run_arm.py --checkpoint-from`).
- **Result:** test τ changes by at most ±0.004, except r256 (−0.012 [−0.021, −0.002]; the snapshot is worse). OOD changes are within ±0.009, and every interval includes zero. **All headline numbers use the final checkpoints.**
- **Route check:** AMB r64's final checkpoint through the same route gives test τ 6.2168 vs the published 6.2184, and OOD 6.4201 vs 6.4177. The checkpoint file is the same, so ≈ 0.002 is the eval noise floor.

### Training curves

- **Ordering:** the rank order shows on validation from about update 2,500 and holds to the end.
- **No late overfitting:** the last point is within 0.0005 full_acc of the best for every rank.
- **r512 vs r1024:** the two curves overlap for the whole second half.
- Plots are on the page (absolute view, and the gap over static r64 at the same update).

## Where the learning went

All numbers below are from `output/dflash-lora/amb_rank/posthoc/posthoc_r<r>.json`, which come from `scripts/dflash_port/backbones/posthoc_dynamics.py` on 600 validation rows and include AMB r64. Training-time series come from GENDIAG `/workspace/yusuf/runs/amb_rank/gendiag/r<r>/diag.jsonl`.

**Does the adapter depend on the prompt?**

| | r4 | r8 | r16 | r32 | r64 | r128 | r256 | r512 | r1024 |
|---|---|---|---|---|---|---|---|---|---|
| ρ pooled, end of training (probe, 96 rows) | 0.08 | 0.18 | 0.24 | 0.34 | – | 0.44 | 0.44 | 0.38 | 0.26 |
| ρ o_proj (posthoc) | 0.23 | 0.56 | 0.53 | 0.52 | 0.50 | 0.65 | 0.64 | 0.58 | 0.40 |
| ρ q_proj (posthoc) | 0.03 | 0.07 | 0.14 | 0.27 | 0.28 | 0.39 | 0.39 | 0.32 | 0.19 |

- ρ = Σ‖ΔWᵢ − mean ΔW‖² / ‖mean ΔW‖²; ρ = 0 is a static adapter.
- o_proj is the most prompt-dependent projection at every rank.
- r64 has no GENDIAG probe; it was trained before the probe existed.

**How many directions does it use?**

- The participation ratio of the centred ΔW (pooled over projections) is 1.02–1.05 up to r32, 1.39 at r64, then 2.1 / 2.3 / 2.6 / 2.8 at r128 / r256 / r512 / r1024, out of 256 available.
- The prompt-dependent part uses one to three effective directions at every rank.

**Does it carry prompt information?**

- **Domain in the condition vectors:**
  - Nearest-centroid domain accuracy (leave-one-out, chance 17 %): 66 % (r4), 75 % (r16), 79 % (r64), 82 % (r128), 89 % (r512/r1024).
  - Condition participation ratio: 1.2 → 5.6.
- **Wrong-input loss gaps** (training objective, wrong − own):
  - other domain: 0.002–0.007;
  - same domain: ≤ 0.0006;
  - null condition: ≤ 0.006 up to r512, but 0.021 at r1024.

**Which part lowered the loss?**

| share of along-path loss drop | r4 | r8 | r16 | r32 | r128 | r256 | r512 | r1024 |
|---|---|---|---|---|---|---|---|---|
| static (A, B, head biases) | 97.8 % | 97.3 % | 96.6 % | 95.3 % | 90.1 % | 87.0 % | 84.2 % | 82.8 % |
| writing (M head weights) | 0.8 % | 1.4 % | 2.2 % | 3.7 % | 8.6 % | 11.5 % | 14.1 % | 15.6 % |
| reading | 1.1 % | 1.0 % | 0.9 % | 0.7 % | 0.8 % | 0.8 % | 0.7 % | 0.4 % |
| trunk | 0.3 % | 0.3 % | 0.3 % | 0.3 % | 0.5 % | 0.8 % | 1.1 % | 1.2 % |

- **Along-path allocation:** Σ over 17,000 updates of g·Δθ per role (trapezoid of in-batch and next-batch gradients), logged in GENDIAG windows.
- **Exact Shapley split of validation τ gain** (switching roles between init and final weights):
  - It agrees up to r128: static largest, writing second.
  - From r256 on it is dominated by interaction: trunk +0.43 / +0.98 / +1.41, writing −0.19 / −0.50 / −0.83 at r256 / r512 / r1024.
  - No role except static changes τ when switched alone, because the heads start at zero.
  - At r ≥ 256 the split measures interaction, not ownership.
- **Objective Shapley:** a split of the training objective on 60 rows (train mode) was also computed. It is not consistent in sign across ranks and is not used.

**Is the reading side starved?**

- **Late in training:** the reading side's relative step ‖Δθ‖/‖θ‖ in the last ten windows is 0.43 of the writing side's at r4 and 0.24–0.26 from r32 up.
- **Whole run:** reading/writing update ratios (final vs init) are 0.41–0.84.
- **Per role:** the writing step grows with rank and the reading step does not.
- Slower, not frozen.

## Reading controls (validation, 600 rows; Δτ vs own adapter [95 % CI])

| | r4 | r8 | r16 | r32 | r64 | r128 | r256 | r512 | r1024 |
|---|---|---|---|---|---|---|---|---|---|
| swap, other domain | −0.031 | −0.051 | −0.066 | −0.095 | −0.105 | −0.120 | −0.124 | −0.131 | −0.114 |
| swap, same domain | −0.006 | −0.014 | −0.014 | −0.014 | −0.015 | −0.016 | −0.015 | −0.026 | −0.023 |
| domain centroid | +0.001 | −0.004 | +0.001 | −0.005 | −0.005 | −0.004 | −0.002 | −0.007 | −0.008 [−0.016, −0.001] |
| mean condition z̄ | −0.007 | −0.018 | −0.032 | −0.036 | −0.051 | −0.058 | −0.062 | −0.069 | −0.057 |
| bias only | −0.229 | −0.219 | −0.221 | −0.202 | −0.177 | −0.136 | −0.088 | −0.062 | −0.058 |

- **Source:** `output/dflash-lora/amb_rank/controls/controls_r<r>.json`; r64: `output/dflash-lora/amb/controls/controls_100k.json`.
- **Domain centroid:** only r1024's interval excludes zero.
- **Swap, other domain:** every interval excludes zero.
- **Swap, same domain:** excludes zero from r8 on; r4 is [−0.012, +0.001].
- **Bias only:** this is the prompt-independent core M = I + b. It is within 0.06 τ of the own adapter at r ≥ 512.

## Cost (per rank; shared 8 × H100 node, all eight lanes at once)

| | r4 | r8 | r16 | r32 | r64 | r128 | r256 | r512 | r1024 | static r64 |
|---|---|---|---|---|---|---|---|---|---|---|
| train h | 10.63 | 10.69 | 10.71 | 10.74 | 10.55 | 10.69 | 10.92 | 11.58 | 13.57 | 8.90 |
| s / update | 2.15 | 2.16 | 2.17 | 2.17 | 2.14 | 2.16 | 2.21 | 2.33 | 2.72 | 1.82 |
| lane wall h (train + eval + test + OOD) | 10.92 | 10.97 | 10.99 | 11.03 | – | 10.97 | 11.28 | 11.93 | 14.02 | – |
| peak GPU allocated GiB | 16.9 | 16.9 | 17.1 | 17.3 | 17.3 | 19.1 | 21.7 | 28.3 | 46.5 | 16.4 |
| peak host RSS GiB | 104 | 103 | 103 | 103 | 149 | 102 | 103 | 103 | 102 | 152 |

- **Analysis after each lane:**
  - Reading controls: 16–25 min.
  - Posthoc: 7.5–14 min.
  - Best-validation test + OOD: 7–10 min.
- AMB r64 and static r64 ran earlier on a less loaded node, with RAM cache 120.

## Interpretation (measurements, not conclusions)

- **Quality:** on NEWMIX 100K at this schedule, AMB quality is monotone in rank up to r256. The next step is smaller (+0.009 test, +0.018 validation), and r1024 adds nothing.
- **Comparison with the big generator:** the in-domain margin over static at r512 matches the big generator's (AMB.md), with fewer trainable parameters (349M vs 449M) and fewer prompt-dependent values (5.2M vs 13.1M). This is a cross-run comparison, not paired.
- **Where the extra rank goes:** mostly into the prompt-independent part.
  - The static share of the loss drop stays above 80 %.
  - The bias-only core recovers more of the own adapter's τ as r grows.
  - The prompt-dependent part stays domain-level with ≤ 3 effective directions.
- **What the prompt contributes:** the per-prompt (within-domain) information the adapter uses stays at ≤ 0.03 τ (same-domain swap) at every rank.
- **OOD:** a small OOD gain over static appears at r128–r512 and is not seen at r64 or r1024. With one seed, it is not established that this is a stable effect of rank.

## Limits

- **Seeds:** one seed per rank. Adjacent-rank differences (0.01–0.03 τ) are the same order as seed spreads, which have not been measured.
- **Schedule:** fixed (lr 1e-4 constant, α/r = 2), so the effective step on M changes with r. The plateau may be a schedule effect rather than a capacity limit.
- **References:** r64 and static r64 were trained earlier on a different node load and with RAM cache 120 (caching only).
- **Timings:** wall times are from a shared node and include contention.
- **Offline only:** acceptance is offline; there is no served (vLLM) speed measurement.
- **Eval noise:** the eval is not bit-exact (≈ 0.002 τ between two evaluations of the same checkpoint).
- **Shapley at r ≥ 256:** interaction-dominated (see above).

## Next (open)

- An lr / α scan at r512 to separate capacity from schedule.
- Seeds at r64, r256 and r512 to size the seed noise.
- Why ρ falls at r1024 while quality holds; the null-condition gap also jumps there.
- Served speculative decoding at r256/r512 for the OOD gain.
- A separate reading-side learning rate, to test whether the per-prompt share can grow.
