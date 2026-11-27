# Experiment matrix: DFlash mirror of the EAGLE-3 generator experiments

**Living document: the planned experiments and ablations, their order and their status.** Keep it current.
- Decisions and the discussion that produced them: §4.
- How to run anything: `examples/dflash-lora/QUICKSTART.md`.
- Results: one brief report per experiment in `reporting/dflash/` (methodology, what is tested, results, notes); fill it after each run.
- Every tier is launched only after a STOP and user approval. Each tier's settings are confirmed with the user before its recipes are written (working rule: experiment-design choices are asked, never assumed).
- **User 2026-11-09 (delegation):** run every planned 4K tier in order (Tiers 2–4, then the 4K parts of Tier 6) without a per-tier STOP, until the 24K data arrives; choices follow this document, and each one the agent makes is logged in §4 round 7. Tier 5 (8K/16K/24K/100K) waits.

## Status board (update when anything changes)

| Tier | Experiments | Recipes / matrix | Runs |
|---|---|---|---|
| T-setup | P0 drafter preparation, 4K store fill + online ≡ offline check; P2 smoke | ✅ `setup.sh`, `fill_store.sh`, `p2/`, `matrices/p2_smoke.yaml` | ✅ done 2026-11-09 (`reporting/dflash/P0.md`, `P2.md`); store push to HF running |
| 1 Main | M0 base / static / generator @4K-1500 + offline M4, M7, D13, D14 | ✅ `m0/`, `matrices/tier1.yaml`, `tier1_final.yaml` (test + OOD) | ✅ done 2026-11-09 (`reporting/dflash/M0.md`, M4, M7, D13, D14; test + OOD) |
| 2 Main ablations | M1 targets (+ statics) · M2 rank (+ D13, D14) · M5 loss | ✅ `m1/`, `m2/`, `m5/`, `training_recipes/`, `matrices/tier2_gpu{0,1}.yaml` (round 7) | ✅ done 2026-11-09 21:42 (`reporting/dflash/M1.md`, `M2.md`, `M5.md`); published to HF |
| 3 Small ablations | M6 · M8 · D1 · D4 · D3 · D5 · D2 (+ statics) | ✅ D1–D5 `d1/`…`d5/`, `matrices/tier3_gpu{0,1}.yaml`; M6 `m6/`, `tier3_m6.yaml`, `tier1_static_kgroups.yaml`; ⚠ M8 (needs code; not run) | ✅ done 2026-11-10 06:08 (`reporting/dflash/D1.md`–`D5.md`, `M6.md`); M8 not run (needs code) |
| 4 Architecture | decoder width first; other axes only if width matters (+ D14) | ✅ `m3/generator_decoder{256,1024}.yaml`, `matrices/tier4_gpu{0,1}.yaml` | ✅ done 2026-11-10 05:11 (`reporting/dflash/M3.md`): width does not matter, other axes not run |
| 5 Scale | M9 pool 4K/8K/16K · 24K store, M10 · best configuration on 100K (M11) | ⬜ settings to confirm | — |
| NEWMIX | New 6-domain dataset: 24K / 102K stores, base + Nemotron-checkpoint cross-eval; 24K static r64 vs generator r64 (MIX100K design), later 102K and per-module heads | ✅ `examples/dflash-lora/newmix/`, `matrices/newmix24k_*.yaml`, `newmix/xeval/` | ✅ stores, base, cross-eval (2026-11-20); ✅ 24K + 102K static r64 / generator r64, 3 ep, evals, reading controls (2026-11-21): generator − static +0.061 (24K) / +0.135 (102K) test, OOD tie — `reporting/dflash/NEWMIX.md` |
| AMB + full FT | Core-matrix generator ΔW = B·M(x)·A (A,B trained, only M dynamic), r 64, per-type M heads, M = I + g(x); NEWMIX 24K / 102K, 3 ep. Future: diagonal M, low-rank M (k = 4) | ✅ done 2026-11-21 (`dflash_port/amb/`) | ✅ 24K/102K trained + evaluated; full FT arm too. Test Δτ vs static: AMB +0.029 / +0.081, full FT +0.116 / +0.224 (24K / 102K). Report `reporting/dflash/AMB.md` |
| 7 ABL24K (user 2026-11-13) | 24K, 2 epochs: static rank 32–1024; loss KL / CE / KL + label gate; generator per-module 1.1B, shared heads r32 / r64 / r128 / r512 | ✅ `examples/dflash-lora/abl24k/`, `matrices/abl24k_*.yaml` | ✅ done 2026-11-14 (`reporting/dflash/ABL24K.md`) |
| 8 100K (user 2026-11-14) | static r512 vs generator r64 (shared heads, decoder 256), KL, 3 epochs on 100K | ✅ `examples/dflash-lora/mix100k/`, `matrices/mix100k_*.yaml` | ✅ done 2026-11-14 (`reporting/dflash/MIX100K.md`) |
| 6 Evals | final eval suite, D6; P5 serving tok/s | ⬜ needs P5 serving port | — |

| 9 New directions (user 2026-11-18) | new 6-domain dataset; P0 parity; small heads (T2L-S), cores B(I+g)A (full / diag / low-rank / joint), Mix-K; per-domain statics + transfer matrix; swap margin, condition dropout, reconstruction pretraining | ⬜ plan `reporting/dflash/experiment_suggestions/plan_new_directions_2026-11-18.md`; dataset being curated (`new_training_resources/`) | — |

**Every future direction and idea (status + source):** `reporting/dflash/FUTURE_DIRECTIONS.md`.

**Open items:**
- **Round 6 (2026-11-09):** implemented: 200 evaluation rows, test and donor splits, one LoRA per row, per-row results, store push/fetch. Out-of-distribution offline set: code done (05d5ad7), being built. Store visibility: **public** (user).
- **Flagged for later:**
  - D7 training block size;
  - same-category donor (code behind `allow_same_category`);
  - feedback-continuation paths (EAGLE-3 only; DFlash refused);
  - bank warmup, replay, prefix refresh;
  - lr/dropout sweep;
  - concurrency and tok/s (P5).

Sources: `notes/04` (GEN-001..013 catalogue), `notes/07` §A (presentation slides 2–19), `examples/eagle3-lora/**`.

## Rules (user, 2026-11-06)

- **Mirror, don't extend.** DFlash repeats the method and every experiment already run for EAGLE-3; nothing new is added on the EAGLE-3 side.
- **No EAGLE-3 runs in this project.** EAGLE-3 numbers come from the existing records (DeepSeek ttt7 base / static / generator = GEN-010/012; Red Hat drafter sweeps = GEN-001..013). Comparisons to them are descriptive (different runs, env drift ≈ 5 %).
- **One seed (42), as EAGLE-3.**
- **Offline evaluation first** (per-position acceptance + τ per domain, `full_acc`, `eal`). Serving (P5, tok/s) is ported later, after the method and training are established.
- DFlash-only ablations are extras.

## 0. Shared protocol

- Frozen base: `z-lab/Qwen3-8B-DFlash-b16` by default (D1); any DFlash drafter prepared with `prepare_dflash_drafter.py` (D12); target Qwen3-8B@`b968826d`; aux layers `[2,10,18,26,34]`+36.
- Recipe mirrors the DeepSeek ttt7 generator recipe (GEN-012): rank 32, α 64 (scale 2), dropout 0.05, AdamW 1e-4, wd 0.01, clip 0.85, warmup 100, token budget 8192, cohorts 1–8, seed 42, conditioning `last`, generator 512/128/64/32/512/2, targets q/k/v/o.
- Family-native differences (logged): loss CE + D-PACE (EAGLE-3: `lk_hybrid` TTT-3), 5 adapted layers (EAGLE-3: 1). Generator heads per module, as EAGLE-3 (round 5).
- Data: r0001 trajectories, 4K pool, 1,500 updates unless the axis is data scale.
- Arms changing capacity/targets get a matched DFlash static LoRA, as in the EAGLE-3 records.

## 1. Mirrored experiments (DFlash only)

| ID | Axis | Values (★ = reference) | EAGLE-3 record | Static control |
|---|---|---|---|---|
| M0 | Headline | base / static LoRA / generator ★ | GEN-010/012 | — (is one) |
| M1 | Target modules | v/o · q/k/v/o ★ · MLP · all | GEN-009/010 | yes, per set |
| M2 | LoRA rank | 8 · 16 · 32 ★ · 64 | GEN-005 | as in record (none) |
| M3 | Generator architecture | decoder_width 256/512★/1024 · encoder_hidden 256/512★/1024 · residual_blocks 1/2★/4 · condition_dim 32/64★/128 | GEN-009/010 | n/a |
| M4 | LoRA coefficient at inference | s = 0.5 · 1 · 2 ★ · 4 · 8 (user 2026-11-07; offline, the 200 fixed rows, per-row table; round 6) | GEN-008 | n/a (M0 checkpoint) |
| M5 | Training loss | CE+D-PACE ★ · CE+exp-decay γ7 · KL · lk_hybrid (EAGLE-3 record: LK / CE / KL) | GEN-006 | n/a |
| M6 | Conditioning size K | 1 · 2 · 4 ★ · 8 | BATCH-002 | yes (one) |
| M7 | Conditioning controls | correct ★ · fixed donor (one LoRA from unseen `*-00002` rows) · cross-category donor (unseen rows); same-category behind a flag (rounds 4, 6) | ablations_v4 | n/a (M0 checkpoint) |
| M8 | Conditioning representation | `last` ★ · `last_mean` | early math study | n/a |
| M9 | Data scale @1,500 upd | pool 4K ★ · 8K · 16K | GEN-001 | yes (4K) |
| M10 | Updates @24K | 2K · 4K · 6K checkpoints of one run | GEN-011 | yes @2K |
| M11 | 100K pool | 100K / 2K updates (record) + ≥ 1.5 epochs (≈ 8.3K) | GEN-013 | — |

**Flagged for possible later addition (not in scope now):**
- bank warmup (GEN-004), feedback continuation (GEN-007), prefix refresh / replay (GEN-006): negative or retired for EAGLE-3;
- same-category random donor control (configured for EAGLE-3 in ablations_v4, never run);
- learning-rate / dropout sweep (never run for EAGLE-3);
- concurrency C1/2/4/8 and all tok/s cells (need P5 serving).

## 2. DFlash-only ablations (extra)

| ID | Axis | Values (★ = default) | Why |
|---|---|---|---|
| D1 | K/V LoRA path | both ★ · context-only · block-only | adapt reading of the target vs denoising of the block; only `both` is vLLM-mergeable |
| D2 | Adapted layers | all 5 ★ · layer 0 only · last only | separates "more adapted layers" from "family" (EAGLE-3 adapts 1 layer) |
| D3 | Generator head sharing | per-module ★ (round 5, as EAGLE-3) · per-type | per-type shares heads across layers: far fewer generator parameters |
| D4 | `fc` context-projection adapter | off ★ · on | adapt how the 5 target layers are fused |
| D5 | Anchor density / D-PACE α | 512/8192 ★ vs 256, 1024 · α 0.5 ★ vs 0.25, 1.0 | DFlash training-signal knobs |
| D6 | Draft length | block 16 ★ vs fewer tokens (e.g. 8) | inference-only; offline per-position acceptance shows it, tok/s needs P5 |

**Flagged — important later addition (user 2026-11-06):** D7 *training block size* — train/evaluate the generator with a block size other than the checkpoint's 16 (e.g. 8, 32). Needs an explicit, identity-recorded `block_drafter.block_size` override (no silent default; raises if it disagrees with the checkpoint unless set). Different checkpoints (e.g. a b8 DFlash) already work with no code change, since block size is read from the drafter config. D6 (fewer tokens at inference) is separate.

## 3. Code requirements (S2–S7) and order: done

1. Every axis is a config value: generic target sets (linear names × layers, `fc`), rank, architecture, per-family loss set, K, conditioning representation, inference-time scale and donor overrides in offline eval, head sharing, kv path, anchor density.
2. Order: agreed in the D11 discussion; see §5 (supersedes the earlier proposal).

## 4. D11 discussion log

### 2026-11-07, round 1 (user)
- **Drafter-agnostic (D12).** The generator must work for any released DFlash drafter, not only `z-lab/Qwen3-8B-DFlash-b16`. Block size, layers, mask id and aux layers already come from the drafter config, checked against the bank. To do:
  - drop z-lab-specific wording from recipes and docs;
  - a compatibility smoke on a second DFlash checkpoint at P0;
  - activations are per drafter, keyed by its aux layer ids.
- **LoRA similarity / dynamism analysis (D13).** Required, mirroring GEN-005 (rank 8/16/32/64: cos within vs between category, dyn_ratio, effective rank, category accuracy). The EAGLE-3 analysis script and metric formulas are not in the repo, so we define our own:
  - computed on ΔW = s·BA per module, exactly via r×r Grams;
  - run on every generator checkpoint, plus static LoRA as the zero-dynamism reference.
- **LoRA coefficient (M4).** Offline sweep: the scale is applied in offline evaluation (no training); tok/s at P5. EAGLE-3's sweep was serving-only (s = 0.5/2/4/8).
- **Rank cost (M2).** Report generator latency (ms per call), parameters and LoRA merge cost next to offline acceptance. tok/s at P5. Resolved in round 3 (D14).
- **Architecture.** Mirror the important EAGLE-3 ablations; not every axis is needed. Priority: target sets (attn ★ / FFN / all, each with a static), then decoder width 256/512/1024. Encoder/condition/residual only if needed.
- **Order (user).** Main runs → small ablations → architecture → scale (24K, 100K; both runnable) → evals.
- **Offline activations.** Requested as an option alongside online extraction, so many runs share one activation store (see round 2).

### 2026-11-07, round 2 (user)
- **Architecture axes are tested on DFlash ourselves.** EAGLE-3 conclusions only set priority and defaults. Decoder width ★ 512 (the presentation slide, "512 > 256", is more recent than GEN-009/010).
- **D2 gets matched static LoRAs** (layer 0 only, last only).
- **Scale strategy.** 4K and 24K are for searching (feasibility + performance) with **offline activation stores** shared by all runs. **100K is the target:** the best configuration is scaled to it afterwards, online or offline; there is disk for a 100K store. The 100K data is local and complete: `datasets/eagle3-qwen3-8b-trajectories-v1/releases/r0002-100k/{chat,code,math,stem}`, 25 subsets each, 3.8 GB. This corrects notes/07, which said "chat only".
- Rank cost: resolved in round 3.

### 2026-11-07, round 3 (user)
- **Rank cost (D14).** Every rank arm (M2), and every architecture arm (Tier 4), answers two questions:
  1. **Does it make the generator stronger?** Offline acceptance: per-position and full-block accept, accept length; plus D13 dynamism.
  2. **Does it speed us up end to end?** Generator latency (ms per call, batch 1 and serving batch), parameter count, LoRA merge/apply cost, and, at P5, tok/s.

  Accept-only wins are reported as "stronger, not faster" until P5 measures tok/s. Cost metrics come from the S6c microbenchmark on the same GPU type, and are recorded next to acceptance in each arm's results.

### 2026-11-07, round 4 (user)
- **Working rule:** experiment-design choices (controls, metrics, data selection, definitions) are asked first, never assumed.
- **M7 donors:** default `correct` / `fixed` / `cross_category` (option C). `same_category` (other validation rows of the same category, never the cohort's own) only behind the `allow_same_category` flag (flagged for later).
- **M4 grid:** 0.5 · 1 · 2★ · 4 · 8. Coefficient 0 is not an experiment; it is a test check (equals the base drafter).
- **M4 / M7 / D13 are small ablations:** they run on one small, fixed, seeded set of **24 validation rows per category (96 rows, 24 cohorts)**, shared by every variant. D13 uses the generator LoRAs of those cohorts (6 per category), with no drafter forward.
- **One full-size reproduction check per evaluated arm:** the trained checkpoint must reproduce training's final validation.
- Confirmed choices:
  - store design and identity (S6b);
  - the `lm_head` refusal (S6a);
  - `fixed` donor = first k rows of the first subset;
  - `cross_category` = next category in sorted order (cyclic);
  - the D13 metric set (cosine in/cross/gap, dyn_ratio, η², effective rank, centroid accuracy);
  - D14 cost measurements;
  - offline-eval output outside the run dir.
- **Matched arms follow EAGLE-3 (GEN-009/010 structure study, `structure_study.training_job`):** base, static LoRA and generator train on the same 4K rows (1K from each `*-00000`) and validate on the same 100-row validation split per category; only `arm` differs. So the ablation rows are shared across arms too. `offline_eval.evaluate_job` takes any job dict (campaign or structure study).

### 2026-11-07, round 5 (user): M0 settings
- **Base arm** = the released drafter, unmodified. It is a separate base-only eval job (`offline_eval.evaluate_base`: no adapter modules, same validation split, rows, cohorts and anchors), it runs first, and it is a priority. An extra test checks that it is bit-identical to the update-0 validation of the generator and static arms (ΔW = 0 at init), for both families.
- **M0 settings:** confirmed as listed.
  - Mirrored from the DeepSeek reference: r0001 4K pool (`*-00000`, 100 validation rows per category); seed 42; 1,500 updates; cohorts of 1–8, 4 per update; lr 1e-4; rank 32 / α 64; q/k/v/o; generator 512/128/64/32/512/2.
  - DFlash: `z-lab/Qwen3-8B-DFlash-b16` pinned at P0; adapters on all 5 layers; CE + D-PACE α 0.5, γ 4.0 (upstream defaults); anchor density 1/16; validation anchor seed 0; K/V path `both`; no `fc` adapter; per-module heads; `simple_flex_attention` with the checkpoint's mask.
- **Operations:**
  - local checkpoints **and** HF Hub push, to `erdem-erdem/dflash-b16-qwen3-8b-{arm}-{targets}-r{rank}-{pool}-{updates}[-{changed setting}]`, **public**;
  - configurable output root (default `/workspace/yusuf/runs/dflash/<tier>/<arm>/`);
  - W&B on by default (`dyn-spec-dflash-v1`), `--no-wandb` to disable;
  - the activation store is filled at P0 and read offline by all M0 runs.
- **Other tiers:** their recipes are written only after each tier's settings are confirmed.

### 2026-11-09, round 6 (user): evaluation rows, one LoRA per row, test set, OOD

Supersedes the row counts of round 4 and the cohort settings of round 5.

- **Evaluation rows:** one fixed, seeded set of **50 rows per category (200)** from the `*-00000` validation split. Training validation, the base eval and every offline eval (reproduction, M4, M7, D13) use it. The 24-row ablation set is retired.
- **Untouched test set:** 50 rows per category from the `*-00001` validation split. Used only for final numbers.
- **Unseen donor pool (M7):** the `*-00002` validation split. Never trained on, never evaluated. Used for `fixed`, `cross_category` and (behind the flag) `same_category`.
- **Overlap check:** all 2,400 r0001 validation rows (6 subsets × 4 categories × 100) were checked against every training row of r0001 (24K) and r0002-100k (100K), by prompt hash and by primary id. There is no overlap.
- **One LoRA per row (generator):**
  - **training:** groups of exactly 1 row, **18 groups per update**, keeping the EAGLE-3 recipe's mean of about 18 rows per update (groups of 1–8 × 4). The static LoRA gets the same episodes, so arms stay matched;
  - **validation:** one LoRA per row (K=1), as in serving (EAGLE-3 GEN-010/012 at C1 generate one LoRA per request);
  - configurable for later trainings; this is the starting setting.
- **M4:** run at K=1. K=4 category means are also reported, for continuity with the EAGLE-3 validation convention.
- **Per-row results:** every offline eval saves each row's metrics (accept length τ, `full_acc`, per-position acceptance). Per-row numbers add up to the category results. M4 gets a per-row × coefficient table: each row's best coefficient, and the headroom of a per-row oracle over the best fixed coefficient. Per-row tok/s needs P5.
- **Out-of-distribution, offline now:** HumanEval, math_reasoning and summarization from `RedHatAI/speculator_benchmarks@2ae86af`, 50 each, selected with the fork's `export_external_validation`. Qwen3-8B responses are generated once, then extracted into the store. Serving needs prompts only; offline teacher-forced evaluation needs responses and hidden states.
- **Activation store:** kept locally and pushed to the HF dataset repo `erdem-erdem/dyn-spec-dflash-store-qwen3-8b-4k`; `setup.sh --fetch-store` downloads it on other boxes.
- **HF naming (user 2026-11-09: everything public; many experiments will follow).** One prefix, `erdem-erdem/dyn-spec-dflash-…`:
  - datasets: activation store `dyn-spec-dflash-store-<target>-<pool>` (`…-store-qwen3-8b-4k`); evaluation sets `dyn-spec-dflash-<set>` (`…-ood-v2`);
  - models, one repo per trained run: `dyn-spec-dflash-<run name>`, with run name `<exp>-<arm>-<targets>-r<rank>-<pool>-<updates>` plus the ablated axis (`…-m0-generator-attn-r32-4k-1500`; later e.g. `…-m2-generator-attn-r16-4k-1500`, `…-d1-generator-attn-kvctx-r32-4k-1500`);
  - each model repo: checkpoint, metrics, offline-eval results and every provenance file (`train_command.txt`, patches, vLLM extraction provenance, drafter `preparation.json`);
  - smoke runs are not published. New recipes set `repo_id` to this name. The M0 recipes keep their earlier `repo_id` (`dflash-b16-qwen3-8b-…`, never created): it is part of the configuration digest of the running Tier 1, so M0 is published under the new names after training.
- **Serving:** the DFlash generator patch is postponed until M0 shows an offline gain. During Tier 1, GPU 1 runs a check on stock vLLM:
  - serve the base DFlash and a static LoRA merged offline into a drafter checkpoint;
  - check that vLLM acceptance matches offline acceptance on the same rows;
  - record baseline tok/s and the noise floor.
- **Reports:** one brief Markdown file per experiment in `reporting/dflash/`.

### 2026-11-09, round 7 (agent, under the user's delegation): Tier 2 settings

Every arm is the M0 recipe with one setting changed (checked mechanically: the resolved configurations differ from `m0/*.yaml` only in the listed fields). Same data, rows, seed, budget (1,500 updates), evaluation protocol and offline evaluations (reproduction, M4, M7, D13, D14).
- **M1 targets:** MLP (`gate/up/down_proj`) and all (attention + MLP), each with a matched static LoRA; attention (q/k/v/o) is M0. As the EAGLE-3 structure study (`structure_ablations_v1/modules`: attention, mlp, all). v/o (the fork's original bank default) is not run: the Tier 2 row lists attn/FFN/all.
  - Generator size (heads per module, 5 adapted layers): attention 2.18B, MLP 4.03B, all 6.21B parameters (EAGLE-3 adapts 1 layer). "all" is close to the 80 GB GPU limit; a GPU out-of-memory failure is recorded as such.
- **M2 rank:** 8 / 16 / 64 (32 is M0), **α = 2 × rank** so the LoRA scale stays 2 (M0; the M4 grid keeps its meaning). The EAGLE-3 record (GEN-005) has no archived configuration; no static control, as the record.
- **M5 loss:** KL (`kl_div`), `lk_hybrid` (the EAGLE-3 generator loss), and CE with fixed exponential position decay γ = 7 (DFlash paper value for block 16); D-PACE α 0.5 elsewhere. CE + D-PACE is M0.
- **Lanes:** `matrices/tier2_gpu0.yaml` (5 generator arms) and `tier2_gpu1.yaml` (2 statics + 3 generator arms), one per GPU, each arm trained then evaluated. W&B run prefix `dflash-` (M0 keeps `dflash-m0-`).
- **HF:** each arm published after its evaluation as `erdem-erdem/dyn-spec-dflash-<run name>` (public) with `push_run.py`.

### 2026-11-09, round 7 (continued): Tier 3 settings

Again one setting changed per arm (checked mechanically against `m0/*.yaml`).
- **D1 K/V path:** `context` and `block` (M0: `both`). Generator only.
- **D2 adapted layers:** `[0]` and `[4]` (the last of 5 draft layers; M0: all), each with a matched static LoRA (round 2).
- **D3 head sharing:** `per_type` (M0: `per_module`).
- **D4 fc adapter:** on (M0: off).
- **D5:** anchor density 256 and 1024 per 8,192 tokens (M0: 512); D-PACE α 0.25 and 1.0 (M0: 0.5).
  - **Caveat (code fact):** the validation anchor count uses the same `anchor_density` (`DFlashFamily.max_anchors`), so the two density arms are validated on a different, larger or smaller anchor sample than every other run. All other arms share identical anchors (paired). Decoupling would add a bank field and change every existing configuration digest, so it is not done; the density arms' reports state the unpaired comparison. The α arms are unaffected.
- **M6 conditioning size K and M8 `last_mean`: not yet scheduled.**
  - M8: the campaign training path supports only `last` (`campaign_config`, `campaign_data.context`), and the store holds only the `last` prompt summary; `last_mean` needs new code and summary re-extraction. Flagged; not run under the "no excessive development" instruction.
  - **M6 design (scheduled, `m6/`, `matrices/tier3_m6.yaml`, `tier1_static_kgroups.yaml`):** groups of K rows change the validation anchor draw (P2 finding: the static LoRA loses ≈ 0.01 at K = 4 with an identical LoRA), so a K-grouped number is compared only with a number of the same grouping (same rows, packs, content-seeded anchors: paired).
    - Arms: generators trained and validated with K = 2, 4, 8 rows per LoRA (`context.min/max_examples = K`, `evaluation_sizes [K]`); episodes per update 9 / 4 / 2 keep about 18 rows per update (18 / 16 / 16; M0: 18 groups of 1).
    - Comparison 1 (paired, at each arm's own K): the M6 generator vs the M0 static LoRA evaluated with the same K grouping (`run_arm --mode eval --group-size K`: K = 2, 8; K = 4 is the plain eval's continuity view).
    - Comparison 2 (paired with M0, serving-like): each M6 generator evaluated with one row per LoRA (`--group-size 1`: the K = 1 view), against M0's generator and static at K = 1. For a K-trained generator, one row is outside its trained K (recorded as such).
    - Code: `run_arm --group-size N` / matrix `group_size` (eval only; its own record `run_record_eval-k<N>.json` and output `<tier>-k<N>`). Default behaviour unchanged.
- **Lanes:** `matrices/tier3_gpu0.yaml` (D1 ×2, D3, D4, D5 α ×2) and `tier3_gpu1.yaml` (D2 ×4, D5 density ×2).

### 2026-11-09, round 7 (continued): Tier 4 settings
- **M3 decoder width** 256 and 1024 (M0: 512), as round 1's priority ("decoder width first; encoder/condition/residual only if width matters"). `family: architecture` (W&B tracking group only), as the EAGLE-3 `structure_ablations_v1/architecture` recipes. Generator heads scale with the decoder width: ≈ 1.1B (256) and ≈ 4.4B (1024) parameters. The other architecture axes are added only if width changes the result.

## 5. Execution tiers (agreed order; each tier launched only after a STOP/approval)

| Tier | Content | Training runs (≈) |
|---|---|---|
| T-setup | P0: convert/check the drafter (+ second DFlash checkpoint, D12); extract the 4K store; online ≡ offline check; P2 smoke | smoke only |
| 1 Main | M0 base / static / generator @4K-1500 + offline extras on that checkpoint: M4 coefficient sweep, M7 donor controls, D13 similarity | 2 |
| 2 Main ablations | M1 target sets attn★/FFN/all (+ statics) · M2 rank 8/16/32★/64 (+ D13 similarity + D14 cost: latency, params, merge) · M5 loss | ≈ 12 |
| 3 Small ablations | M6 K · M8 last_mean · D1 kv path · D4 fc · D3 head sharing · D5 anchors/α · D2 layers (+ statics) | ≈ 16 |
| 4 Architecture | (+ D14 cost) decoder width 256/512★/1024, then encoder/condition/residual only if width matters | 2–8 |
| 5 Scale | M9 pool 4K/8K/16K · 24K store, M10 (2K/4K/6K) · then the best configuration on 100K (M11) | ≈ 5 + 100K |
| 6 Evals | final eval suite, D6 draft length; P5 serving tok/s (coefficients, rank cost, concurrency) | 0 |


## BACKBONES (done 2026-11-27)

10 NEWMIX 24K runs: backbone arms M, A1, A2, A3, D3, C1, C2, C3 and the big generator with cross-apply contrastive loss λ 0.1 / 0.05. Plan: `dflash_port/backbones/PLAN.md`. **Status (2026-11-27): all 10 trained, evaluated, analysed, on HF (private).** Report `reporting/dflash/BACKBONES.md`, page https://claude.ai/artifact/QAQ517RYbo36kNWMPdhstj.

| # | Run (recipe `examples/dflash-lora/backbones/…`) | Arm | Matrix | lr | Notes | Status |
|---|---|---|---|---|---|---|
| 1 | `mlp.yaml` newmix24k-bb-mlp-r64-3ep-kl | M | backbones24k_mlp | 1e-4 | unembed ×1/32 | done, test τ 6.106 |
| 2 | `attn_self.yaml` newmix24k-bb-attn-self-r64-3ep-kl | A1 | backbones24k_attn_self | 1e-4 | unembed ×1/32 | done, test τ 6.105 |
| 3 | `attn_cross.yaml` newmix24k-bb-attn-cross-r64-3ep-kl | A2 | backbones24k_attn_cross | 1e-4 | unembed ×1/32 | done, test τ 6.109 |
| 4 | `attn_crossonly.yaml` newmix24k-bb-attn-crossonly-r64-3ep-kl | A3 | backbones24k_attn_crossonly | 1e-4 | unembed ×1/32 | done, test τ 6.106 |
| 5 | `denoise.yaml` newmix24k-bb-denoise-k4-r64-3ep-kl | D3 | backbones24k_denoise | 1e-4 | unembed ×1/32, K 4, checkpointing | done, test τ 6.108 |
| 6 | `conv1d.yaml` newmix24k-bb-conv1d-r64-3ep-kl | C1 | backbones24k_conv1d | 1e-4 | unembed ×1/32 | done, test τ 6.107 |
| 7 | `conv2d.yaml` newmix24k-bb-conv2d-r64-3ep-kl | C2 | backbones24k_conv2d | 1e-4 | unembed ×1/32 | done, test τ 6.109 |
| 8 | `hyperconv.yaml` newmix24k-bb-hyperconv-r64-3ep-kl | C3 | backbones24k_hyperconv | 1e-4 | unembed ×1/32 | done, test τ 6.105 |
| 9 | `contr0p1.yaml` …-pt256-contr0p1 | big gen + contrastive λ 0.1 | backbones24k_contr0p1 | 1e-4 | +152 % compute | done, test τ 6.158 |
| 10 | `contr0p05.yaml` …-pt256-contr0p05 | big gen + contrastive λ 0.05 | backbones24k_contr0p05 | 1e-4 | | done, test τ 6.164 |
