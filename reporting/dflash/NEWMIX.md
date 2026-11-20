# NEWMIX: static LoRA vs generator on the new 6-domain dataset (24K and 102K, 3 epochs)

- **Status:** 24K done (2026-11-20 17:44); 102K running (started 17:32 / 17:43). One seed per arm.
- **Requested by the user (2026-11-20, mandate, user away):** 4 trainings (24K and 102K × static r64 and generator r64,
  3 epochs) on the new dataset, val / test (100 rows per domain) / OOD v4, W&B, HF, report and results page,
  including NEWMIX vs Nemotron 24K relative gains and a per-domain analysis.
- **Working record:** `dflash_port/newmix/` (PLAN, PROGRESS, TODO, DECODING_CHECK, EVALUATION, XEVAL).
- Numbers: `output/dflash-lora/newmix/analysis/analysis.json` (`scripts/dflash_port/newmix/analysis.py`, 5,000-resample
  paired bootstrap, stratified by domain). τ = accepted length per 16-token block incl. the bonus token; acceptance
  rate = (τ − 1) / 15; "all" = mean over the 6 domains (OOD: over the 12 benchmarks).

## TL;DR (24K)

- **The generator beats the rank-matched static LoRA in distribution, for the first time in this project:**
  generator − static = **+0.061 τ [+0.045, +0.077]** on test and +0.061 [+0.045, +0.077] on validation (different
  rows). Most of it is formal (+0.23 test / +0.18 val), then roleplay (+0.06) and code (+0.05); math, science, chat
  ≈ 0.
- **Out of distribution it does not:** OOD v4 generator − static = −0.019 [−0.038, −0.001].
- **Both arms gain clearly over the base drafter:** test static +0.242 [+0.221, +0.264] (+5.0 % acceptance rate),
  generator +0.303 [+0.280, +0.326] (+6.2 %); OOD v4 +0.225 / +0.205.
- **New data beats Nemotron data on the new domains:** on the same NEWMIX test rows the Nemotron-trained ABL24K static
  r64 gains +0.182; NEWMIX 24K static − that checkpoint = +0.060 [+0.045, +0.076], on OOD v4 +0.044 [+0.029, +0.059].
- **Caveat:** the generator has 448.8M parameters, the r64 static ≈ 8.5M; at 24K on Nemotron a larger static rank
  closed such gaps (ABL24K). Whether the generator reads the individual prompt or routes by domain is not yet
  measured (no donor pool in these jobs; its LoRAs are strongly domain-dependent: η² 0.73, centroid accuracy 0.82,
  dyn_ratio 0.26). Reading controls are planned after the 102K runs.

## Setup

| | Static r64 | Generator r64 |
|---|---|---|
| Run | `newmix24k-static-lora-attn-r64-3ep-kl` | `newmix24k-generator-attn-r64-3ep-kl-pt256` |
| Data | NEWMIX 24K: 4,000 rows × 6 domains (release n0001-102k subsets 0–3; Qwen3-8B answers, r0001 sampling) | same |
| Schedule | 3 epochs = 4,000 updates × 18 rows; validation every 250 | same |
| Loss / optimizer | KL to the target + D-PACE (α 0.5); AdamW lr 1e-4, wd 0.01, clip 0.85, warmup 100; seed 42 | same |
| Adapter | q/k/v/o of all 5 drafter layers, rank 64, α 128 | same targets / rank; one LoRA generated per prompt; heads shared per type, decoder 256, condition 32; 448,790,720 parameters |
| Train time (H100, both GPUs busy) | 131 min | 141 min |
| Eval | validation / test 600 rows each (100 per domain, stratified by sub-domain), OOD v4 1,010 rows | same |
| HF (public) | `erdem-erdem/dyn-spec-dflash-newmix24k-static-lora-attn-r64-3ep-kl` @ a0f26045 | `…-newmix24k-generator-attn-r64-3ep-kl-pt256` @ f88636ee |
| W&B | `dflash-newmix24k-static-lora-attn-r64-3ep-kl-gseed42` (5a1ae0b23f6c24e2) | `dflash-newmix24k-generator-attn-r64-3ep-kl-pt256-gseed42` (c329254dd019bee9) |

Store: `erdem-erdem/dyn-spec-dflash-store-qwen3-8b-newmix24k` @ dee6e7f1 (public; 54,820 entries, 1.53 TB).

## Results (24K)

| Arm | val τ | test τ | OOD v4 τ |
|---|---:|---:|---:|
| base drafter | 5.996 | 5.859 | 6.161 |
| static r64 | 6.228 | 6.102 | 6.386 |
| generator r64 | **6.290** | **6.163** | 6.367 |

The 102K section, per-domain tables and the NEWMIX vs Nemotron comparison follow when the 102K runs finish.
