# LHTRAIN: train the long-horizon (refreshing) generator, and the 24K feature comparison (plan, 2026-12-04)

Two tracks, requested by the user on 2026-12-04:

- **Track A (long horizon):** train a generator that re-emits its LoRA every P tokens on the thinking data
  (`t0001-nemotron-100k`) and measure its effect on drift. Several training runs may run in parallel.
- **Track B (24K features):** train, test and observe the no-think NEWMIX 24K generator with two new inputs: UltraBERT
  features and the target's mean-pooled prompt states. Compare them with the existing 24K arms. 2 GPUs, now.

Also requested: a storage estimate for an activation store of the 100K thinking data. It is in
[`../STORAGE.md`](../STORAGE.md) §6 (raw 38.5 TB, projected 12.8 TB), together with the inventory of existing stores.
Background: [`../longhorizon/PLAN.md`](../longhorizon/PLAN.md) (metric §4, methods §5),
[`../longhorizon/ROADMAP.md`](../longhorizon/ROADMAP.md), [`../longhorizon/DESIGN_SPACE.md`](../longhorizon/DESIGN_SPACE.md),
`reporting/dflash/WINPROBE.md`, `reporting/dflash/THINKDATA.md`.

## 1. Decisions

| # | Decision | Source |
|---|---|---|
| D1 | Track A data: all 100,000 train rows of `t0001-nemotron-100k`. Eval: its validation 600 / test 600 and OOD v4 1,010 (thinking answers) | user (AMB r64, all 100K) |
| D2 | Track A arm: **AMB r64** (shared A, B; per-refresh 64×64 core), cut-point objective over P ∈ {0, 256, 512, 1024, 2048}, one model for all P (longhorizon PLAN §5) | user |
| D3 | Refresh condition: **trailing-window mean** of the target's aux layers 2/10/18/26/34 (20,480 dims, raw) over the 1,024 tokens before the refresh point c. At c = 0 (answer start) that is the last 1,024 prompt tokens. Replaces today's last-token summary | user (WINPROBE: window means identify their trace, last token is weak) |
| D4 | Target states for Track A: **online extraction, shared vLLM servers**, no store. Per-request files in `/dev/shm` (256 GB tmpfs) | user (2026-12-04, after STORAGE.md) |
| D5 | Track B baselines: the existing NEWMIX 24K big generator r64 (last-token T-aux; test τ 6.163) and static r64 (6.102), same recipe; only the input changes | user |
| D6 | Track B uses the existing `activation-store-newmix24k` (no extraction). 2 GPUs | user ("everything is available") |

## 2. Training-code limits to lift (both tracks; Track A needs all of them)

| Limit | Where | Change | Check |
|---|---|---|---|
| Bank context 8,192 | bank config `hidden_states.sequence_length`; checked for equality by `local_campaign.read_trajectories` against the release's `cache_spec` | New thinking bank config with **40,960**. Rewrite `cache_spec.hidden_states.sequence_length` in the 4 `data.json` of `t0001-nemotron-100k` to 40,960 (metadata only; parquet unchanged) and re-push those files to HF | the loader reads the release with the new bank; fingerprints recomputed |
| Microbatch token budget 8,192 | `optimization.token_budget` (`data.py:273–279` raises for longer rows) | **40,960** for Track A recipes (multiple of the FlexAttention block 128). Rows are packed up to the budget, so one 36K row is one microbatch | smoke: peak GPU memory at 40,960 tokens per microbatch, s/update |
| OOD context 8,192 | `ood_set.CONTEXT_LENGTH` | Parameter (default 8,192 for the old sets, 40,960 for the thinking OOD v4) | old OOD evals unchanged (regression) |
| Study max output 8,192 | `study_inputs.py:111` | Read from the bank's `sequence_length` instead of the constant | unit test |
| Replay / online feedback bounds | `study_replay.py:39,53`, `online_feedback.py:105` | Not on Track A's path. They follow the bank value automatically; no change | — |
| Eval anchors and position logging | teacher-forced eval samples 512 anchors per 8,192 tokens | Scale anchors with length (same density) and log τ per 1,024-token position bin (the drift harness `drift_nemotron.sh` already does this; reuse it) | base drafter curve reproduces the R0 drift (τ 4.12 → 2.47 on rows ≥ 16K) |
| Online extraction of long rows | `online_activations.py` requests whole rows | Request only the prefix the step needs: tokens [0, c + P + 16) for a cut at c. At 7.8K tokens per row on average this roughly halves the extracted tokens | request ≡ row slice on 32 rows |
| Shared extractors | one `online.endpoint` per trainer | Allow a list of endpoints (round-robin), so N trainers share M servers. Files per request are already isolated (`{request id}.safetensors`, each trainer deletes only its own) | 2 trainers × 1 server smoke, no lost or crossed files |
| Window-mean condition | the summary is the last prompt token, `online_activations.py:197` | New summary type `window_mean(c, 1024)` computed from the extracted states, so no extra request | equals a direct numpy mean on 32 rows |
| Generator input width | `condition_layers` must divide the summary width (`backbones.py:395`) | Track B UltraBERT input: `condition_layers` = number of UltraBERT layers used | unit test |

All changes are additive (new fields with the old defaults), so earlier run identities do not change. The regression
suite runs before any training starts.

## 3. Track A: arms

| Arm | What | Why |
|---|---|---|
| **A1 AMB-long, window mean** (main) | D2 + D3 | the method |
| **A2 static-long r64** | static LoRA, same data and steps | separates long data from the generator |
| **A3 AMB-long, last token at c** | D2 with today's summary type, taken at c | is the window mean better in training, not only in WINPROBE's probe? |
| References, no training | base drafter; AMB r64 NEWMIX-102K (existing) with refresh P ∈ {0, …, 2048}; static r64 102K | zero line; today's model zero-shot on long answers |

Evaluation (longhorizon PLAN §4): τ(t) per 1,024-token bin on the thinking validation / test / OOD v4, for every arm ×
P ∈ {0, 256, 512, 1024, 2048}. Stale-KV refresh (serving-faithful) is the primary setting. Report AUG(T) at
T = 4K / 8K / 16K / 32K and paired stratified bootstrap CIs. The fixed-row view (rows ≥ T) corrects for survivorship.

**Eval extraction:** the eval rows are fixed (2,210 rows, 15M tokens) and every arm × P evaluates them. A raw eval
store of **0.74 TB** extracts them once and keeps the existing eval code unchanged. Online is the alternative, at 15M
tokens per eval pass per arm.

## 4. Track B: arms (NEWMIX 24K, no thinking)

| Arm | Generator input | Source |
|---|---|---|
| B0 (existing) | last prompt token, layers 2–34 (20,480) | test τ 6.163, W&B c329254dd019bee9 |
| B-static (existing) | none | test τ 6.102 |
| **B1 target mean pool** | mean over all prompt tokens of layers 2–34 (20,480 dims, same width as B0) | from the newmix24k store's full entries (prompt slice); written once as a summary cache, ≈ 2.2 GB for 27.4K rows |
| **B2 UltraBERT** | UltraBERT mean over the prompt text, layers concatenated | precomputed once on 1 GPU (minutes) for the 24K train + 1,200 eval + 1,010 OOD prompts |

Everything else is equal to B0: big generator r64, KL, 3 epochs, 4,000 updates, 18 rows per update, LR 1e-4,
`pt256`, the same seed. Evaluation on validation / test / OOD v4 uses the existing harness, then the paired bootstrap
against B0 and static. Reading controls, as for B0: domain-mean ΔW and the GENDIAG stage probe (is the per-row part
larger than B0's?).

UltraBERT variant (my choice, overridable): **UltraBERT-150M**, mean over the prompt's tokens, layers 12/18/24
concatenated (3 × 768 = 2,304 dims, `condition_layers` 3; the model has 24 layers of width 768). Prompts are
encoded whole (WINPROBE ran UltraBERT on inputs up to 32,768 tokens). In WINPROBE, U150-ctx had the highest whitened retrieval (0.85 vs T-L34 0.78).

## 5. Schedule (8 × H100, from the go)

| Phase | Hours (est.) | GPUs | Work | Gate |
|---|---|---|---|---|
| B-prep | 0 – 1 | 0 | UltraBERT features (B2); prompt mean pool from the store (B1); 2 recipes | features cover every train / eval / OOD row |
| **B-train** | 1 – ≈ 4 | 0, 1 | B1 and B2 in parallel, ~2 h 10 each (B0 took 2 h 09) | W&B, checkpoints |
| B-eval | ≈ 4 – 5 | 0, 1 | val / test / OOD v4 + paired bootstrap + reading controls → `reporting/dflash/FEAT24K.md` | — |
| A-code | 0 – ≈ 10 (CPU + GPU 2) | 2 | §2 limits, cut-point sampler, window-mean summary, multi-endpoint online, refresh eval with position bins; unit tests + regression | regression green; online ≡ row slice |
| A-eval store | ≈ 2 – 3 | 3 | raw eval store of the thinking val / test / OOD v4 (0.74 TB) | fill compare |
| A-baselines | ≈ 3 – 6 | 3, 4 | base / AMB-102K × P / static-102K on thinking test + OOD | base reproduces R0 drift |
| A-smoke | ≈ 10 – 11 | 2–7 | 60 updates each of A1/A2/A3 with 1, 2 and 3 servers: s/update and data wait | sets the server:trainer ratio and the epoch count |
| **A-train** | ≈ 11 – … | 2–7 | e.g. 2 vLLM servers + 3 trainers (A1, A2, A3) + 1 GPU for evals, or 3 + 3, as the smoke says | W&B, private HF snapshots |
| A-eval + report | after training | 0–7 | matrix arms × P, curves, AUG, CIs → `reporting/dflash/LHTRAIN.md` | — |

**Track A training time** is unknown until the smoke. The epochs are a decision (§6): 1 epoch = 5,556 updates
(100K / 18); 3 epochs = 16,667. At an assumed 5–10 s per update, one epoch is 8–15 h and three are 1–2 days.

## 6. Open (to decide)

- Track A epochs: 1 (783M tokens, 1.7× the tokens of NEWMIX 102K × 3 epochs) or 3.
- Track A arms: A1 + A2 + A3 as proposed, or a different set.
- Eval store for the thinking eval sets (0.74 TB), or online eval.

## 7. Risks

- **Online throughput:** each run re-extracts its rows every epoch (STORAGE.md §6). The smoke sets the ratio, and
  if trainers wait on data most of the time, fewer arms run at once.
- **Memory at 40K-token microbatches:** the drafter's attention over context + anchors at 36K tokens. Fallback:
  truncate the context the drafter sees to the last N tokens before the cut (a separate, explicit choice).
- **/dev/shm:** per-request files are ≈ 49 KB per token, about 7 GB per update per trainer at full rows and ≈ 3.5 GB
  with prefix requests. 256 GB holds that with margin. Files are deleted after reading.
- **The other box's full-data AMB run** shares /workspace. Track A writes only checkpoints (and the 0.74 TB eval store).
