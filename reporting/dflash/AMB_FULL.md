# AMB_FULL: AMB core generator r64 on the full 1.2M-row NEWMIX data (online extraction)

- **Page:** https://claude.ai/artifact/A7aV5hxkKEBDPXFZoohQv2 (private until shared). Source:
  `reporting/dflash/pages/amb_full/` (built by `scripts/dflash_port/amb_full/build_page.py`).
- **Working record:** `dflash_port/amb_full/` (PLAN with decisions, PROGRESS with commands and numbers, TODO).
- **Model (private):** https://huggingface.co/erdem-erdem/dyn-spec-dflash-newmixfull-amb-attn-r64-3ep-kl-pt256
  (checkpoint, provenance: train/eval/vLLM commands, patches, checksums; `training-snapshot/` every 5,000 updates).
- **W&B:** `dyn-spec-dflash-v1`, run `dflash-newmixfull-amb-attn-r64-3ep-kl-pt256-gseed42` (id 74951b22e5d1ea86).
- **Paired comparison output:** `output/dflash-lora/amb_full/compare_vs_100k.md` (`compare_arms.py`, 10,000 resamples).

## Setup

| item | value |
|---|---|
| method | AMB core generator (ΔW = (α/r)·B·M(x)·A, M = I + g(x), per_type heads), rank 64 / α 128; same as `newmix/amb_r64_100k.yaml` |
| data | release `n0002-full`: all 1,195,092 train rows of `erdem-erdem/dyn-spec-train-1.4M-decontaminated`, Qwen3-8B answers (NEWMIX decoding: T 0.7, top-p 0.8, top-k 20); 107,100 reused from n0001, 1,093,092 generated |
| training | 199,182 updates × 18 single-row episodes (3 epochs; domain drawn uniformly), lr 1e-4 constant, KL + D-PACE, seed 20261109 |
| activations | online: vLLM extractor on GPU 1, file backend; 4.26 B tokens, 209 TB of hidden states streamed (never stored) |
| evaluation | NEWMIX validation (600 rows) / test (600) and OOD v4 (1,010), the same rows as the 100K runs |
| trainable parameters | 23,609,536 |
| wall clock | 147.7 h (6.15 days): 137.5 h updates, including 36.2 h waiting for data (21 %); 5.0 h one-time prompt summaries; 1.1 h validation |
| restarts | none (one launcher process, one matrix attempt, 2026-11-29 03:29 → 2026-12-05 07:40 UTC) |

## Measurements

τ = accepted length per draft block including the bonus token (block 16), macro mean over domains (benchmarks for
OOD). Δ against AMB r64 100K, 95 % paired bootstrap CI over rows, stratified by domain.

| arm | val τ | test τ | OOD τ | Δτ test | Δτ OOD |
|---|---|---|---|---|---|
| **AMB r64, full 1.2M** | **6.481** | **6.362** | **6.504** | **+0.144 [+0.126, +0.162]** | **+0.086 [+0.067, +0.106]** |
| AMB r512, 100K | 6.388 | 6.272 | 6.438 | +0.054 [+0.037, +0.070] | +0.020 [+0.003, +0.038] |
| AMB r64, 100K (reference) | 6.331 | 6.218 | 6.418 | – | – |
| static LoRA r64, 100K | 6.259 | 6.138 | 6.408 | −0.081 [−0.095, −0.066] | −0.010 [−0.027, +0.007] |

- Against static r64 100K, the full run gains +0.224 τ on test and +0.096 τ on OOD (differences of the rows above).
  Against AMB r512 100K, it gains +0.090 on test.
- **Test by domain (Δτ vs AMB r64 100K):** formal +0.401 [+0.327, +0.480], code +0.229, roleplay +0.094, math +0.060,
  science +0.040, chat +0.039. All CIs exclude 0.
- **OOD v4 by benchmark:** the largest gains are gsm8k +0.251, math500 +0.144, math-reasoning +0.138, humaneval +0.106
  and mt-bench +0.103. The CIs of aime25, livecodebench, qa, rag and translation include 0.
- **Validation curve (full_acc, every 2,500 updates):**
  - 0.4447 at 0 (the base value), 0.4598 at 10K, 0.4630 at 25K, 0.4656 at 50K, 0.4680 at 100K, 0.4690 at 150K,
    0.4697 at the end. The best was 0.4699 at 185K.
  - The curve was still rising slowly at the end: +0.0007 over the last 50K updates.
  - **At equal update counts it matches the 100K run:** 0.4598 vs 0.4600 at 10K, and 0.4624 at 17.5K vs 0.4614 at the
    end of the 100K run (17K).
- **Same evaluation path:** the full run's own validation re-evaluation is 0.4698 vs 0.4697 at training time. For
  comparison, the rank-sweep report gives 6.331 / 6.218 / 6.418 for AMB r64 100K, identical to the table above.

## Implementation status

- Training, validation re-evaluation, test, OOD v4, private publish and hub snapshots: done.
- Reading controls (done 09:02) and posthoc dynamics (done 09:16): sections below. The launcher's first attempt
  failed because `gendiag/common.py` always requested activation-store read mode and this run has no store. Fixed on
  2026-12-05 (store mode only when the recipe has a store); rerun against a live extractor with
  `ANALYSES_ONLY=1 scripts/dflash_port/amb_full/run.sh` (08:31–09:16).
- GENDIAG training-time logs (every 250 updates; snapshots at 2.5K–175K): `/workspace/yusuf/runs/amb_full/full/gendiag/`;
  summaries `output/dflash-lora/amb_full/gendiag_{summary,steps}.json` (probe series via `amb_rank/aggregate.gendiag`).

## Reading controls (validation, 600 rows; Δτ when the row's own adapter is replaced, 95 % CI)

| replace own adapter with | AMB r64 full | AMB r64 100K | AMB r512 100K |
|---|---|---|---|
| same-domain swap | −0.049 [−0.061, −0.038] | −0.015 [−0.024, −0.007] | −0.026 [−0.035, −0.017] |
| cross-domain swap | −0.229 [−0.255, −0.206] | −0.105 [−0.123, −0.088] | −0.131 [−0.149, −0.113] |
| domain-mean ΔW | −0.025 [−0.034, −0.016] | −0.005 [−0.012, +0.002] | −0.007 [−0.015, +0.001] |
| global-mean ΔW | −0.117 [−0.136, −0.099] | −0.047 [−0.061, −0.034] | −0.067 [−0.082, −0.054] |
| mean + top-1 PCA direction of own ΔW | −0.037 [−0.048, −0.027] | −0.003 [−0.011, +0.004] | −0.017 [−0.027, −0.007] |
| mean + top-4 PCA directions | −0.003 [−0.008, +0.003] | +0.003 [−0.000, +0.007] | −0.001 [−0.007, +0.004] |
| prompt-free part (head biases only) | −0.169 [−0.189, −0.150] | −0.177 [−0.196, −0.159] | −0.062 [−0.075, −0.049] |
| no adapter | −0.485 [−0.518, −0.453] | −0.336 [−0.362, −0.311] | −0.393 [−0.422, −0.365] |

Own-adapter τ: 6.472 (full), 6.323 (100K r64), 6.380 (100K r512).

- The domain-mean adapter now loses −0.025 τ against the row's own adapter. At 102K this cost was not detectable
  (−0.005, CI includes 0), and the big generator at 102K had −0.016 (`AMB.md`).
- The same-domain swap costs −0.049, equal to the big generator at 102K (−0.049).
- With the full data, AMB is no longer only a domain router: part of its gain depends on the row's own prompt.
- The prompt-specific part is low-dimensional. Keeping the mean plus 4 principal directions of the own ΔW recovers
  the own τ within the CI; 1 direction does not (−0.037).
- Files: `/workspace/yusuf/runs/amb_full/full/analysis_controls.json` (copy in `dflash_port/amb_full/`).

## Post-hoc dynamics (`backbones/posthoc_dynamics.py`; final checkpoint vs reconstructed init, 600 validation rows)

| measure | AMB r64 full | r64 100K | r128 100K | r512 100K |
|---|---|---|---|---|
| ρ o_proj / q / k / v | 0.68 / 0.33 / 0.27 / 0.29 | 0.50 / 0.28 / 0.20 / 0.25 | 0.65 / 0.39 / 0.30 / 0.32 | 0.58 / 0.32 / 0.27 / 0.23 |
| participation ratio (pooled) | 2.05 | 1.39 | 2.11 | 2.61 |
| objective gap: same-domain / other-domain / null prompt | 0.0012 / 0.0106 / 0.0047 | 0.0005 / 0.0057 / 0.0033 | 0.0004 / 0.0066 / 0.0034 | 0.0005 / 0.0053 / 0.0059 |
| condition PR / domain centroid acc. | 3.04 / 0.85 | 2.31 / 0.79 | 2.99 / 0.82 | 4.86 / 0.89 |
| train-mode val τ init → final | 5.81 → 6.28 | 5.81 → 6.13 | 5.81 → 6.14 | 5.81 → 6.18 |
| straight-path share: static / trunk / writing / reading | 54 / 44 / −7 / 8 % | 65 / 7 / 23 / 5 % | 64 / 27 / 4 / 5 % | −50 / 260 / −133 / 23 % |
| reading / writing final update ratio | 0.40 | 0.75 | 0.78 | 0.45 |

- Prompt dependence and the dimension of the prompt-specific space are larger than for r64 on 100K and about equal
  to r128 on 100K, at the same rank and parameter count.
- Building the adapter from another prompt of the same domain raises the training objective 2.4× more than at
  100K (0.0012 vs 0.0005). This agrees with the reading controls.
- **Straight-path attribution:** the static A, B still carry the largest share (54 %), but the trunk share rises
  from 7 % to 44 % and the writing heads turn slightly negative. That is the interaction pattern the rank sweep
  showed from r256 on. The shares are a split of one path, not of the training trajectory.
- The final AdamW update ratio of reading to writing is 0.40, lower than at 100K (0.75). The reading side still
  moved 0.71 of its final norm from init (0.62 at 100K).
- Files: `/workspace/yusuf/runs/amb_full/full/analysis_posthoc.json` (copy in `dflash_port/amb_full/`).

## Training-time measurements (GENDIAG, 96 validation probe rows)

| update | dyn ratio (prompt dependence of ΔW) | effective rank of the prompt-specific part | domain centroid acc. | mean ‖ΔW‖ |
|---|---|---|---|---|
| 14,500 | 0.236 | 1.33 | 0.82 | 225 |
| 31,250 | 0.315 | 1.48 | 0.84 | 291 |
| 98,250 | 0.321 | 1.90 | 0.83 | 432 |
| 199,000 | 0.299 | 2.19 | 0.85 | 554 |
| *ref.: AMB r32 / r128 100K at 17,000* | 0.253 / 0.308 | 1.04 / 2.16 | 0.42 / 0.77 | 276 / 287 |

- Prompt dependence rises until about 30K updates, then stays at 0.30–0.33.
- The effective rank of the prompt-specific variation and the adapter norm keep growing until the end. By the end
  the r64 full run spans as many directions as r128 did on 100K rows.
- **Gradient share by role** (static A, B / trunk / writing heads / reading):
  - at 18K: 0.90 / 0.06 / 0.03 / 0.02;
  - at 199K: 0.49 / 0.27 / 0.19 / 0.05.
  - Learning moves from the static low-rank basis toward the prompt-dependent parts. The static A, B keep moving:
    movement from init 2.0× at 18K, 5.8× at the end.
- The reading/writing relative step ratio stays at 0.1–0.5 throughout. The reading side does not collapse.
- Window (trajectory) logging was not enabled for this run, so there is no loss-change allocation. The straight-path
  attribution comes from posthoc_dynamics.

## Limitations and open questions

- **Data and compute are confounded.** The full run had 12× more rows and 12× more updates. Its curve equals the
  100K run's up to 17K updates, so the measured gain comes with training longer on fresh rows. Whether training
  longer on the 100K rows (many more epochs) would also gain is not tested. The 100K run's validation was flat from
  about 15K updates.
- **One seed per arm.** The CIs cover row sampling only.
- **Uniform domain sampling** repeats formal rows about 4.5× and math rows about 2× over the run. The formal gain could
  partly reflect repetition rather than coverage.
- **Online extraction is not bit-reproducible** (bf16 batch-composition effects, at most about 1e-3 relative). The
  60-update online/offline smokes agreed within 2e-5 on validation.
- **Offline acceptance only.** These are teacher-forced τ estimates, not vLLM serving speed-ups.
