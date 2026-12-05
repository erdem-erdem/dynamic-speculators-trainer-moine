# TTSCMP: trained drafters on the drift page, and Test-Time Speculation as the baseline to beat (plan, 2026-12-05)

Requested by the user on 2026-12-05:

1. The LHTRAIN artifact. **Done:** https://claude.ai/artifact/TLdw3mHpH3AZWXvjKSUD9z (source
   `reporting/dflash/pages/lhtrain/`, built by `scripts/dflash_port/lhtrain/build_page.py`).
2. On the "Long-Horizon Drift Plan" page (https://claude.ai/artifact/N4C4f1pRH7sj56JaNfpw4e, source
   `reporting/dflash/pages/longhorizon/`), the section "Does the base drafter drift?" shows the base drafter's τ by
   answer position (orange) for NEWMIX and Nemotron. Add every trained model to that graph and evaluation.
3. Implement **Test-Time Speculation** (TTS; Kumar, Sanghavi, Das, arXiv 2605.09329, NeurIPS 2026; code
   github.com/avinkumarUT/test-time-speculation, cloned read-only to `../external/tts/repo`) and draw it as a
   green-yellow dotted line: the method to outperform.

Commit regularly; the user pushes at the end. Working record: this directory (PLAN, TODO, PROGRESS). Code:
`scripts/dflash_port/ttscmp/`.

## 1. What the drift page measures (examined)

- `drift.py` (`scripts/dflash_port/longhorizon/`): one HF target forward per row, the base z-lab drafter at anchors
  every 16th answer position, τ = leading run of draft slots equal to the target argmax + 1, pooled per 1,024-token
  bin. `refresh_eval.py` is identical to it for the base drafter (selftest, 2026-12-04).
- **NEWMIX panel** (`data.drift`): 2,210 thinking answers in `output/dflash-lora/longhorizon/evals_think`
  (groups newmix-test 600, newmix-validation 600, ood-v4 1,010), sets "newmix", "ood", "all".
  - The OOD v4 prompts equal the release's OOD v4 prompts, but **the answers are other samples** (16 of 1,010
    identical). So LHTRAIN's OOD numbers cannot be dropped in; every model is evaluated on these 2,210 rows.
- **Nemotron panel** (`data.drift_nemotron`): 2,400 pilot answers (`longhorizon/pilot_nemotron`) on
  `r0002-100k` **train** prompts. **All 2,393 distinct pilot prompts are in the Track A training set**
  (`t0001-nemotron-100k` train, checked 2026-12-05). Trained models cannot be shown on these rows. The Nemotron
  panel for trained models uses the held-out thinking test (600 rows; same 4 categories), where every LHTRAIN model
  and the base are already evaluated (`output/dflash-lora/lhtrain/eval/*/test`). The page keeps the base curve on the
  pilot rows and says which rows each curve uses.

## 2. TTS: the method (examined; repo + paper, 2026-12-05)

TTS adapts the speculator **during generation** by online distillation from the verify pass. The paper's
acceptance-length runs for Qwen3-8B + DFlash (Table 1) are batch size 1, **full-weight** mode, with:
- **Drafter:** `z-lab/Qwen3-8B-DFlash-b16`, the same drafter as our base.
- **Update schedule:** stride **S = 1** (one update every verify round), **lr 1e-5**, 1 Adam step on that round only.
- **Optimizer:** Adam with betas (0.9, 0.999), eps 1e-8, no weight decay, fp32 master weights and moments, gradient
  clip 1.0.
- **Loss `lk`:** −log Σ_x min(p, q) on the 15 drafted positions, all of them (no acceptance mask), weighted by
  exp(−k/7), normalised.
- **Targets:** target rows 0..14 pair with draft positions 1..15.
- **Trainable parameters:** all drafter weights the block uses (q/k/v, norms, o, MLP); fc, hidden_norm,
  embedding and lm_head (the target's) stay frozen.
- **Context K/V are never recomputed:** each committed token keeps the K/V of the weights current when it was
  appended. Tokens are appended before the update of the same round.
- **Per request:** the drafter resets at the start of every request; there is no warm-up and no phase reset.

Repo files: `python/sglang/srt/speculative/{dflash_tts.py,dflash_lora_tts.py,tts_loss.py,dflash_worker.py}`;
defaults in `server_args.py`; protocol in `experiments/tts/README.md`, `run_bs1.py`.
- **Paper/code inconsistency:** the paper text says DFlash uses KL, the repo's bs=1 protocol uses `lk`. We follow the
  code.
- **lr:** the paper never states its bs=1 lr; 1e-5 comes from the repo.

Paper results for Qwen3-8B, AL DFlash → TTS:

| Benchmark | DFlash | TTS | Gain |
|---|---:|---:|---:|
| AIME25 | 3.1 | 4.2 | +33 % |
| LiveCodeBench | 2.9 | 4.5 | +55 % |
| MATH500 | 3.8 | 4.3 | |

The gain grows with output length (Fig. 5: AIME24 +15 % at 0–10K, +78 % at 10–20K, +183 % at 20–30K). A per-request
LoRA mode (rank 16 on q/o/gate_up/down, lr 1e-4, k/v frozen) exists for batched serving.

## 3. Design decisions (mine; the user can override)

| # | Decision | Why |
|---|---|---|
| T1 | **Re-implement TTS in our teacher-forced harness** (`scripts/dflash_port/ttscmp/tts_eval.py`), with the repo's bs=1 defaults (full-weight, S=1, lr 1e-5, lk, γ 7, clip 1.0, fp32 Adam, reset per row) | Our metric is teacher-forced τ on fixed answers; running their SGLang fork live gives a different metric on different (freshly generated) answers. The in-harness version is directly comparable to every curve on both pages |
| T2 | **Serving-faithful update schedule:** walk each answer in verify rounds as SGLang would. Draft at anchor a, accept τ tokens against the reference answer, next anchor a + τ, commit context K/V for [a, a + τ) with the current (pre-update) weights, then one update. Update targets are the target's distributions at the reference positions a … a+14 (the approximation the repo's README calls (b)) | The number and timing of updates match serving: ≈ answer length / τ rounds, ≈ 3–4× the 16-grid. A target re-run on the drafted tokens every round (exact past the first rejection) is ≈ 2,000 extra 8B forwards per row; it stays an optional check (T6) |
| T3 | **Measure on the same 16-grid as every other curve:** each grid anchor g is scored with the weights the serving walk has when it reaches g, and with the stale context K/V of that moment | Keeps τ(t), AUG and the paired bootstrap identical to LHTRAIN and the drift page. The walk's own AL (tokens / rounds) is reported too, for comparison with the paper |
| T4 | **Stale context K/V cache, incremental** (per layer: K/V of the fc features with the k_proj/v_proj/k_norm of the time), single-block forward written against our DFlash modules | The DFlash context K/V depend only on the target features and that layer's k/v weights, so an exact incremental cache is cheap. Recomputing with the latest weights would deviate from TTS |
| T5 | Arms: **TTS on the base drafter** (the paper's method, the line to beat); optional **TTS-LoRA** (r16, lr 1e-4); optional **TTS on top of A2 / A5** (complementary?) | The first is what was asked; the others answer "can TTS and our generators stack?" |
| T6 | Validation before the full runs: (a) lr = 0 reproduces the base grid τ (exactly, up to bf16 tiling); (b) lk loss and weights against an independent computation; (c) on OOD v4's AIME25 and LiveCodeBench rows, compare TTS's relative AL gain with the paper's Table 1 (+33 %, +55 %) and the length trend of its Fig. 5; (d) optional: their SGLang fork live at bs=1 on a few AIME/LCB prompts if it installs in a separate venv within ≈ 1 h | Faithfulness of the re-implementation |
| T7 | Drift page: one model-selector for the "Does the base drafter drift?" chart. Base stays orange; TTS green-yellow dotted (#b5c800 light / #cfe23a dark); trained models in the LHTRAIN colours; generators at P = 256 (P = 0 selectable). Same change on the LHTRAIN page | As asked |

## 4. Steps

| Phase | What | GPUs | Output |
|---|---|---|---|
| P0 | This plan, TODO, PROGRESS; commit | — | docs |
| P1 | `refresh_eval.py --split lhnewmix` (and `lhood`): the 2,210 drift-page rows from `longhorizon/evals_think`. Evaluate base (must equal the drift page's curve), static102k, amb102k (P 0/256), A2, A1, A3, A4, A5 (P 0/256) | 8, ≈ 1 h | `output/dflash-lora/ttscmp/eval/<model>/` |
| P2 | TTS harness: stale-cache single-block forward, serving walk, grid scoring, Adam/fp32 masters; unit checks T6 a/b; smoke on 20 rows | 1 | `scripts/dflash_port/ttscmp/tts_eval.py` |
| P3 | TTS sanity vs the paper (T6c) on OOD AIME25 + LCB (130 rows) | 2–4 | PROGRESS note |
| P4 | Full TTS runs: thinking test 600 + OOD v4 1,010 (release answers, for LHTRAIN) and the 2,210 drift-page rows. Estimate ≈ 30–100 s per row → ≈ 50 GPU-h, ≈ 6 h on 8 GPUs (measure in P2) | 8 | eval dirs as P1 |
| P5 | Analysis: TTS cells and pairs (best arm − TTS, A2 − TTS) in `lhtrain/analysis.py` and a drift-page summary; drift page + LHTRAIN page rebuilt and republished; report section `reporting/dflash/TTSCMP.md` | — | pages, report |
| P6 | Optional (T5, T6d): TTS-LoRA, TTS on A2/A5, live SGLang check | as free | — |

## 5. Risks and open points

- **Teacher forcing.** Answers were sampled at T 0.6, and TTS adapts toward the target's argmax/distribution on
  these reference answers. The same caveat holds for every arm, but TTS learns from them online, so its τ reflects
  how well it fits this particular answer as it unfolds.
- **Approximation (b) of the update target** after the first rejection: if TTS's in-harness gain falls short of the
  paper on AIME/LCB, run the exact variant (target forward on the drafted block, T2) on a subset.
- **Cost.** A full-weight Adam step on ≈ 1 B parameters every round dominates. If it is slower than ≈ 100 s per row,
  shard rows over GPUs (no cross-row state) and keep P4 to test + OOD + NEWMIX.
