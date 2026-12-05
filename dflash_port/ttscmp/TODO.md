# TTSCMP TODO (plan: PLAN.md; log: PROGRESS.md)

Legend: [x] done · [~] running · [ ] open. V# = validation step (PLAN §5).

## P0 Plan
- [x] LHTRAIN artifact published (https://claude.ai/artifact/TLdw3mHpH3AZWXvjKSUD9z)
- [x] Drift page examined: NEWMIX 2,210 rows; Nemotron pilot = Track A train prompts, so use the held-out test
- [x] TTS paper read in full (31 pages: method, Tables 1–18, App. B–F)
- [x] Repo read: `experiments/tts/README.md`, `run_bs1.py`, `run_bs1_al.sh`, `DFLASH_TTS_DESIGN.md`, `dflash_tts.py`
      (block forward, `compute_loss`, `step`, `_backward_and_step`), `tts_loss.py`, the worker hooks, the tests
      (`test_tts_loss.py`, `test_dflash_block_forward.py` `reference_forward`, `bf16_reference.py`),
      `accept_length_curve.py`, `benchmarks.py`, `render_prompts.py`
- [x] PLAN rewritten around reuse; TODO; PROGRESS
- [x] Commit

## P1 Trained models on the drift-page rows
- [x] `scripts/dflash_port/ttscmp/eval_drift_rows.sh`: 8 models × lhnewmix + lhood, generators at P 0 and 256
- [x] Check: the base curve equals the drift page's `data.drift` curve (same rows, same τ)
- [x] Log per-model pooled τ in PROGRESS; commit (page curves are reasoning-only)

## P2 Their fork, installed and tested
- [x] `uv venv external/tts/venv`
- [x] First install failed: the `sglang-grpc` Rust extension needs a Rust compiler
- [x] Install from `external/tts/build_src`: a `git archive` copy with only the Rust ext stanza removed
      (`logs/build_src_pyproject.diff`; that extension serves only `--grpc-mode`)
- [x] V0 (all pass): `test_tts_loss.py`, `test_dflash_tts.py`, `test_dflash_block_forward.py` (GPU, then `TTS_TEST_DEV=cpu` if
      the GPU path fails); log PASS/FAIL counts
- [x] Server smoke (live smoke 2, 2026-12-05 06:52): `sglang.launch_server` with Qwen3-8B + z-lab DFlash (local paths), `--speculative-dflash-tts-enable`,
      1 short request; check the log lines "DFlash TTS enabled (full-weight)" and "request summary: … updates=…"

## P3 Live ground truth (V1)
- [x] `render_prompts.py qwen3-8b` (GPQA: skip if gated for the cached login)
- [x] Wrapper (`live/run_live.py` + `live/drive.py`; `--mem-fraction 0.55`, absolute paths): their `run_bs1.py` with `--target models/qwen3-8b`,
      `--draft <z-lab local>`, `--extra-server-args "--speculative-accept-log-dir …"`, one benchmark per GPU, provenance
      (repo SHA, commands, checkpoint SHA-256)
- [x] Smoke: 2 prompts × 2 arms (smoke 1: TTS OOM at 0.75; smoke 2 passed)
- [~] Full: 7 benchmarks × **8 prompts** (cost; TTS serves at 21 tok/s) × {baseline, tts_s1}, GPUs 0–2 (`runs_n8`)
      (killed by the reboot at 27/32 AIME answers; resumed 08:37 on GPUs 0–1)
- [ ] Table vs paper Table 1; AL vs output length (`accept_length_curve.py`) vs Fig. 5; PROGRESS; commit

## P4 Harness TTS (ours, teacher-forced)
- [x] `tts_vendor.py`: `lk_per_position`, `compute_loss`, `position_weights` copied with the Apache-2.0 notice and
      the commit SHA
- [x] `tts_harness.py`:
      - block forward on our DFlash modules, with a stale per-layer context K/V cache
      - the serving walk (T2)
      - update targets *exact* and *ref* (T3)
      - fp32 masters + clip + Adam + write-back
      - grid τ + walk AL (T5)
      - reset per row
      - `--lr 0` mode
- [x] V2: loss vs theirs (their venv)
- [x] V3: block forward and gradients vs their `reference_forward` (float64) and `DFlashBlockForward`
- [x] V4: 1 and 5 updates vs `DFlashTTSState.step` (bf16 weights, fp32 masters)
- [x] V5: `--lr 0`: no bias over 300 rows (Δτ +0.00025, CI ±0.003; bf16 tie flips only)
- [x] Time per row measured; P6 cost estimate in PROGRESS; commit

## P5 Calibration on live answers (V6, V7)
- [ ] Harness baseline walk on the live baseline answers vs the live accept logs (AL ±2 %, rounds ≥ 95 % equal)
- [ ] Harness TTS *exact* on the live TTS answers vs live (AL ±5 % per benchmark)
- [ ] *ref* vs *exact* gap; PROGRESS; commit

## P6 Full harness TTS runs (*ref*)
- [x] Reboot at 07:53 killed it at 245/1,200 lhnewmix rows → `shard_prior.json`
- [x] Deadline resume (PLAN §9): `--fused-adam` (V4f + V4f-e2e pass), `--balance`, `--stop-at`, `prior`; smoke
- [~] 6 shards on GPUs 2–7: lhnewmix → test → lhood, stop 18:15 UTC (lhood is cut)
- [-] OOD v4 release 1,010: dropped (deadline; same prompts as lhood)
- [ ] Merge; PROGRESS; commit

## P7 Analysis, pages, report
- [ ] `lhtrain/analysis.py`: TTS cells; pairs model − TTS
- [ ] Drift-page summary for the 2,210 rows
- [ ] Drift page (N4C4f1pRH7sj56JaNfpw4e): model selector in "Does the base drafter drift?"
      - NEWMIX + Nemotron (held-out test rows; base pilot curve kept, labelled)
      - TTS green-yellow dotted
      - live Fig. 5 panel
      - `get_artifact`, then republish
- [ ] LHTRAIN page: TTS line + pairs; republish
- [ ] `reporting/dflash/TTSCMP.md`; AGENTS.md pointer; commit

## P8 Optional
- [ ] TTS on A2 and A5 (does it stack?)
- [ ] TTS-LoRA (r16, lr 1e-4, `kl` λ 0.9)
- [ ] `kl` loss arm
- [ ] Live runs with static adapters merged into the drafter (static102k, A2), with and without TTS
