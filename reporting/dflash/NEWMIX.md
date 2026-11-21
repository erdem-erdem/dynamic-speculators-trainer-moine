# NEWMIX: static LoRA vs generator on the new 6-domain dataset (24K and 102K, 3 epochs)

- **Status:** all four runs trained and evaluated (24K done 2026-11-20 17:44; 102K static 2026-11-21 02:38, 102K
  generator 03:28). One seed per arm. Reading controls: see the section below.
- **Requested by the user (2026-11-20, mandate, user away):** 4 trainings (24K and 102K × static r64 and generator r64,
  3 epochs) on the new dataset, val / test (100 rows per domain) / OOD v4, W&B, HF, report and results page,
  including NEWMIX vs Nemotron 24K relative gains and a per-domain analysis.
- **Working record:** `dflash_port/newmix/` (PLAN, PROGRESS, TODO, DECODING_CHECK, EVALUATION, XEVAL).
- **Results page:** Data artifact https://claude.ai/artifact/MGQfFU1j2M2k8HKFNhtsuu (private until shared); source
  `scripts/dflash_port/newmix/page/index.html`, datasets from `scripts/dflash_port/newmix/export_page_data.py`.
- Numbers: `output/dflash-lora/newmix/analysis/analysis.json` (`scripts/dflash_port/newmix/analysis.py`, 5,000-resample
  paired bootstrap, stratified by domain). τ = accepted length per 16-token block incl. the bonus token; acceptance
  rate = (τ − 1) / 15; "all" = mean over the 6 domains (OOD: over the 12 benchmarks). Intervals are 95 %.

## TL;DR

- **The generator beats the rank-matched static LoRA in distribution, and the gap grows with data.**
  generator − static: 24K **+0.061 [+0.045, +0.077]** test (+0.061 validation); 102K **+0.135 [+0.117, +0.154]**
  test (+0.126 [+0.106, +0.147] validation). Validation and test are different rows and agree.
- **Data scaling is where the arms differ.** 102K − 24K (4.25× the rows, 4.25× the updates): static +0.036
  [+0.026, +0.046] test, generator +0.110 [+0.091, +0.129]. The static r64 nearly saturates at 24K; the generator
  keeps learning (its validation curve is still rising at the end, see the page).
- **Out of distribution (OOD v4, 1,010 rows / 12 benchmarks):** 24K generator − static −0.019 [−0.038, −0.001];
  102K +0.020 [+0.001, +0.039]. Essentially a tie at both sizes: the in-distribution advantage does not transfer.
- **vs base (test):** 24K static +0.242 (+5.0 % acceptance rate), 24K generator +0.303 (+6.2 %); 102K static +0.278
  (+5.7 %), **102K generator +0.413 [+0.383, +0.443] (+8.5 %)**. OOD v4: +0.225 / +0.205 / +0.246 / +0.267.
- **Where the generator's advantage sits:** formal (102K test +0.465, val +0.446), code (+0.138 / +0.150), roleplay
  (+0.098 / +0.063), math (+0.078 / +0.068); science and chat ≈ 0 at both sizes.
- **NEWMIX vs Nemotron, relative acceptance-rate gain on each family's own test set:** NEWMIX 24K static +5.0 %,
  generator +6.2 % vs Nemotron 24K static +3.1–3.2 %, generator +3.5 %. At ≈ 100K: NEWMIX static r64 +5.7 %,
  generator +8.5 % vs Nemotron MIX100K static r512 +4.7 %, generator r64 +4.5 %. Absolute Δτ on the NEWMIX set
  (+0.24 to +0.41) is also larger than Nemotron runs on their own set (+0.20 to +0.29). The NEWMIX base starts lower
  (τ 5.86 vs 7.25), so part of this is headroom. See "Is the new data easier to teach?".
- **Reading controls:** the 24K generator acts as a domain router (domain-mean LoRA −0.001 vs its own); at 102K a
  small per-prompt part appears (domain mean −0.016 [−0.027, −0.006], same-domain donor −0.049). Most of the 102K
  lead over static is domain routing plus a higher-rank average update; see "Reading controls".
- **Caveats (unchanged):** the generator has 448.8M parameters, the r64 static 8.5M. On Nemotron 100K a rank-512
  static matched the generator (MIX100K); **a high-rank static on NEWMIX 102K has not been run**, so "generator beats
  static" holds for matched rank, not matched parameters. One seed per arm.

## Setup

| | Static r64 | Generator r64 |
|---|---|---|
| Runs | `newmix{24k,100k}-static-lora-attn-r64-3ep-kl` | `newmix{24k,100k}-generator-attn-r64-3ep-kl-pt256` |
| Data | NEWMIX 24K: 4,000 rows × 6 domains (release n0001-102k subsets 0–3); 102K: 17,000 × 6 (subsets 0–16); Qwen3-8B answers, r0001 sampling | same |
| Schedule | 3 epochs: 24K 4,000 updates, 102K 17,000 updates × 18 rows; validation every 250 (24K) / 500 (102K) | same |
| Loss / optimizer | KL to the target + D-PACE (α 0.5); AdamW lr 1e-4, wd 0.01, clip 0.85, warmup 100; seed 42 | same |
| Adapter | q/k/v/o of all 5 drafter layers, rank 64, α 128; 8,519,680 parameters | same targets / rank; one LoRA generated per prompt; heads shared per type, decoder 256, condition 32; 448,790,720 parameters |
| Train time (H100, both GPUs busy) | 24K 131 min; 102K 8 h 35 min | 24K 141 min; 102K 9 h 05 min |
| Eval | validation / test 600 rows each (100 per domain, stratified by sub-domain), OOD v4 1,010 rows | same |
| HF (public) | 24K `erdem-erdem/dyn-spec-dflash-newmix24k-static-lora-attn-r64-3ep-kl` @ a0f26045; **102K not uploaded** (quota) | 24K `…-newmix24k-generator-attn-r64-3ep-kl-pt256` @ f88636ee; **102K not uploaded** (quota) |
| W&B (dyn-spec-dflash-v1) | 24K 5a1ae0b23f6c24e2; 102K 6b8aa3fe1ea9844e | 24K c329254dd019bee9; 102K edb22e8636ff35e9 |

Stores: 24K `erdem-erdem/dyn-spec-dflash-store-qwen3-8b-newmix24k` @ dee6e7f1 (public; 54,820 entries, 1.53 TB).
102K (5.5 TB local) **only partly uploaded**: from ≈ 20:00 on 2026-11-20 every commit returned "You have exceeded your
public storage space"; repo `…-newmix100k` @ a9bb9bd6 holds 47,350 files, the push was stopped, nothing deleted. The
102K model uploads failed with the same error (repos exist, empty). Resume commands: `dflash_port/newmix/PROGRESS.md`.

## Results

| Arm | val τ | test τ | OOD v4 τ |
|---|---:|---:|---:|
| base drafter | 5.996 | 5.859 | 6.161 |
| 24K static r64 | 6.228 | 6.102 | 6.386 |
| 24K generator r64 | 6.290 | 6.163 | 6.367 |
| 102K static r64 | 6.259 | 6.138 | 6.408 |
| 102K generator r64 | **6.386** | **6.273** | **6.428** |
| Nemotron ABL24K static r64 (checkpoint, on these rows) | — | 6.041 | 6.342 |
| Nemotron MIX100K static r512 (checkpoint) | — | 6.106 | 6.412 |
| Nemotron MIX100K generator r64 (checkpoint) | — | 6.081 | 6.387 |

Paired differences (Δτ, 95 % CI):

| Comparison | validation | test | OOD v4 |
|---|---:|---:|---:|
| 24K generator − static | +0.061 [+0.045, +0.077] | +0.061 [+0.045, +0.077] | −0.019 [−0.038, −0.001] |
| 102K generator − static | +0.126 [+0.106, +0.147] | +0.135 [+0.117, +0.154] | +0.020 [+0.001, +0.039] |
| 102K static − 24K static | +0.031 [+0.022, +0.041] | +0.036 [+0.026, +0.046] | +0.022 [+0.010, +0.033] |
| 102K generator − 24K generator | +0.096 [+0.078, +0.115] | +0.110 [+0.091, +0.129] | +0.061 [+0.041, +0.081] |
| 102K static − Nemotron MIX100K static r512 | — | +0.032 [+0.014, +0.050] | −0.004 [−0.021, +0.013] |
| 102K generator − Nemotron MIX100K static r512 | — | +0.167 [+0.139, +0.195] | +0.016 [−0.004, +0.037] |

## Per domain

τ per domain (test; validation in parentheses):

| Domain | base | 24K static | 24K generator | 102K static | 102K generator |
|---|---:|---:|---:|---:|---:|
| math | 9.121 (9.644) | 9.359 (9.844) | 9.374 (9.882) | 9.375 (9.858) | 9.453 (9.926) |
| code | 7.729 (7.576) | 8.041 (7.860) | 8.088 (7.924) | 8.098 (7.899) | 8.236 (8.049) |
| science | 5.562 (6.169) | 5.771 (6.357) | 5.788 (6.375) | 5.793 (6.372) | 5.816 (6.401) |
| chat | 3.474 (3.365) | 3.585 (3.472) | 3.588 (3.482) | 3.596 (3.489) | 3.603 (3.489) |
| roleplay | 2.552 (2.555) | 2.648 (2.670) | 2.704 (2.724) | 2.656 (2.681) | 2.755 (2.744) |
| formal | 6.717 (6.664) | 7.206 (7.166) | 7.434 (7.351) | 7.308 (7.258) | 7.772 (7.705) |

102K generator − static per domain: test formal +0.465, code +0.138, roleplay +0.098, math +0.078, science +0.023,
chat +0.007; validation formal +0.446 [+0.370, +0.531], code +0.150 [+0.087, +0.216], math +0.068 [+0.037, +0.099],
roleplay +0.063 [+0.027, +0.105], science +0.030 [−0.008, +0.067], chat −0.000 [−0.029, +0.027].

Reading: formal (SQL / Lean / TikZ) gains most from any adaptation (102K generator +1.056 over base on test) and
holds most of the generator's advantage; code follows. Chat and roleplay start lowest (τ ≈ 2.5–3.5) and gain least:
open-ended text is hard to draft regardless of adapter. Science and chat show no generator advantage at either size.
Sub-domain and formal-task tables (6–17 rows per cell, noisy) are on the results page.

## Is the new data easier to teach?

Relative acceptance-rate gain over each family's own base drafter, each on its own test set (NEWMIX 600 rows,
Nemotron 500 rows):

| Run | base τ | run τ | Δτ | acceptance-rate gain |
|---|---:|---:|---:|---:|
| NEWMIX 24K static r64 (3 ep) | 5.859 | 6.102 | +0.242 | +5.0 % |
| NEWMIX 24K generator r64 (3 ep) | 5.859 | 6.163 | +0.303 | +6.2 % |
| NEWMIX 102K static r64 (3 ep) | 5.859 | 6.138 | +0.278 | +5.7 % |
| NEWMIX 102K generator r64 (3 ep) | 5.859 | 6.273 | +0.413 | +8.5 % |
| Nemotron MIX24K static r32 (3 ep) | 7.251 | 7.447 | +0.196 | +3.1 % |
| Nemotron MIX24K generator r32 (3 ep) | 7.251 | 7.469 | +0.217 | +3.5 % |
| Nemotron ABL24K static r64 (2 ep) | 7.251 | 7.454 | +0.203 | +3.2 % |
| Nemotron ABL24K generator r64 (2 ep) | 7.251 | 7.468 | +0.217 | +3.5 % |
| Nemotron MIX100K static r512 (3 ep) | 7.251 | 7.542 | +0.291 | +4.7 % |
| Nemotron MIX100K generator r64 (3 ep) | 7.251 | 7.530 | +0.278 | +4.5 % |

- At 24K the NEWMIX runs gain ≈ 1.6× (static) and ≈ 1.8× (generator) the relative acceptance-rate increase of the
  Nemotron 24K runs, and more in absolute τ too (+0.24 / +0.30 vs +0.20 / +0.22).
- Training curves (page): the Nemotron 24K runs flatten after about a third of training; the NEWMIX runs keep
  improving to the end, the 102K generator most clearly.
- Limits of the comparison: the two test sets differ in content and difficulty; the NEWMIX base starts lower (more
  headroom, mostly chat / roleplay, which however gain least); Nemotron MIX24K is rank 32 and ABL24K 2 epochs. The
  Nemotron checkpoints evaluated on NEWMIX rows gain +0.18 to +0.25 there, below the NEWMIX-trained arms
  (24K static − ABL24K static r64 on NEWMIX test +0.060 [+0.045, +0.076]), so matching the training domain matters.
- So: on this evidence the drafter learns more from the new data per row, and the generator profits from it more
  than the static LoRA; whether that is "easier" data or "more headroom" cannot be fully separated with one target
  and two different test sets.

## Reading controls

Run after training (`scripts/dflash_port/newmix/queue_controls.sh` → GENDIAG `controls.py`) on each generator's
600 validation rows (100 per domain); outputs `output/dflash-lora/newmix/controls/controls_{24k,100k}.json`, logs
`/workspace/yusuf/runs/newmix/controls_{24k,100k}.log`. Δτ vs the row's own generated LoRA (low-rank variants) or the
own ΔW through the dense path (mean / centroid / coef / pca); 95 % paired bootstrap within subset (2,000 draws).
controls.py pools τ slightly differently from analysis.py (own τ 6.282 / 6.377 vs 6.290 / 6.386 there).

| Variant (what replaces the row's own LoRA) | 24K Δτ | 102K Δτ |
|---|---:|---:|
| no LoRA (base) | −0.294 [−0.319, −0.270] | −0.390 [−0.421, −0.361] |
| head biases only (prompt-free part) | −0.285 [−0.310, −0.261] | −0.376 [−0.406, −0.347] |
| LoRA of a row from another domain (swap_cross) | −0.074 [−0.090, −0.060] | −0.181 [−0.204, −0.159] |
| mean ΔW over all rows ("average patch") | −0.029 [−0.041, −0.017] | −0.092 [−0.110, −0.076] |
| decoder fed the mean condition (zbar) | −0.030 [−0.043, −0.019] | −0.105 [−0.124, −0.088] |
| LoRA of another row, same domain (swap_same) | −0.015 [−0.024, −0.006] | −0.049 [−0.062, −0.036] |
| mean ΔW of the row's domain (centroid) | −0.001 [−0.008, +0.006] | −0.016 [−0.027, −0.006] |
| ΔW̄ + top-8 principal directions of the row's deviation (pca_8) | −0.004 [−0.008, −0.000] | +0.002 [−0.004, +0.008] |
| ΔW̄ + 2 × deviation (coef 2) | −0.088 [−0.101, −0.076] | −0.153 [−0.170, −0.136] |

Share of rows where the own LoRA gives higher τ than: swap_same 0.46 / 0.51, swap_cross 0.58 / 0.67, centroid
0.42 / 0.46 (24K / 102K; ties count as not higher). PCA of the per-row ΔW deviations: the top direction explains 46 %
(24K) / 40 % (102K), top 4: 93 % / 81 %, top 16: 99.7 % / 97.7 %.

Reading (measurements, not a final explanation):
- **The generated LoRAs are read, not ignored:** a LoRA from another domain costs −0.07 (24K) / −0.18 (102K).
- **24K: the generator is essentially a domain router.** The domain-mean ΔW reproduces it (−0.001); a same-domain
  donor costs only −0.015. **102K: some within-domain, per-prompt signal appears:** centroid −0.016 [−0.027,
  −0.006], same-domain donor −0.049, and the deviation needs ≈ 8 principal directions instead of ≈ 1–4.
- **Rough decomposition of the validation gap to the static r64** (approximate: τ definitions differ by ≈ 0.01).
  The generator's average patch scores 6.254 (24K) / 6.287 (102K), against the static r64 at 6.228 / 6.259.
  So the gap splits into three parts:

  | Part of the gap | 24K | 102K |
  |---|---:|---:|
  | Better single update: the average of rank-64 updates is higher-rank than one r64 LoRA | ≈ 0.026 | ≈ 0.028 |
  | Domain routing (centroid − mean) | ≈ 0.028 | ≈ 0.076 |
  | Within-domain, per-prompt part | ≈ 0.001 | ≈ 0.016 |

  The growth of the generator's lead from 24K to 102K is mostly domain routing, with a small but non-zero per-prompt
  part at 102K.
- Overshooting the deviation (coef 2) hurts, and pushing it the wrong way (coef −1) hurts more: the deviations
  carry real information. The PCA projection with a few directions is enough, so that information is low-dimensional.

## Open questions / next steps

- High-rank static (r256 / r512) on NEWMIX 102K: does parameter count close the +0.135 gap, as it did on Nemotron?
- Seeds: one per arm; the 24K and 102K gaps are consistent across validation and test, but no seed variance yet.
- Per-module generator (user-mentioned follow-up) vs the shared-head design used here.
- HF: free public storage, then resume the 102K store and model uploads.
