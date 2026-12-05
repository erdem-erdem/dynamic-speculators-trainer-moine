# TTSCMP: Test-Time Speculation against the trained drafters, on the drift-page rows and the thinking test (2026-12-05)

**Question.** Test-Time Speculation (TTS; Kumar, Sanghavi, Das; arXiv 2605.09329 v3; code
github.com/avinkumarUT/test-time-speculation @ bee77c8) updates the drafter's weights *during* each answer, from the
target's verify logits, and resets at every prompt. It is the published answer to the long-answer drift that our
long-horizon work targets. How far does it go on our metric and rows, and how does it compare with the drafters we
trained (static LoRAs and refreshing generators, LHTRAIN)?

**Status.** __STATUS__

Plan: [`dflash_port/ttscmp/PLAN.md`](../../dflash_port/ttscmp/PLAN.md) (§9: the deadline resume). Working record:
[`dflash_port/ttscmp/PROGRESS.md`](../../dflash_port/ttscmp/PROGRESS.md). Code: `scripts/dflash_port/ttscmp/`.
Pages: drift page https://claude.ai/artifact/N4C4f1pRH7sj56JaNfpw4e (source `reporting/dflash/pages/longhorizon/`),
LHTRAIN page https://claude.ai/artifact/TLdw3mHpH3AZWXvjKSUD9z.

## Setup

### Two measurements

1. **Live, on the authors' server** (their SGLang fork, unchanged; `live/run_live.py` calls their `run_bs1.main()`
   and keeps the answers). Qwen3-8B + the z-lab DFlash drafter (revision 9b41424b, SHA-256 equal to our copy), one
   request at a time, the bs = 1 protocol of their Table 1: full-weight updates, LK loss, lr 1e-5, one update per
   verify round, reset at every prefill. Arms: `baseline` (same server, no updates) and `tts_s1`. Deviations:
   **8 prompts per benchmark, not 32** (TTS serves at ≈ 26 tok/s, so 32 × up to 32K tokens is ≈ 14 GPU-h per
   benchmark); GPQA◇ skipped (gated for the cached HF login); `--mem-fraction-static 0.55` instead of 0.75 (the
   1.05B-parameter TTS state needs ≈ 17 GB; 0.75 ran out of memory; baseline answers are bit-identical at both).
   Acceptance length (AL) = tokens per verify round from the server's accept logs; AL by output length with their
   `examples/tts/accept_length_curve.py`.
2. **Harness, teacher-forced, on our rows** (`tts_harness.py`), so TTS sits on the same metric, rows and blocks as
   every trained drafter: τ = leading run of draft tokens matching the target's argmax, plus one, for a 16-token
   block anchored at every 16th answer position ("grid τ"), binned by answer position. The harness walks each
   answer as the server would (blocks anchored where the previous round's acceptance ends), updates after every
   round with the round's target rows (*ref* targets: the target's logits on the answer itself), and scores the grid
   anchors it passes with the weights of that round, before the update. Rows: the 2,210 drift-page answers (NEWMIX
   1,200 + OOD 1,010; `lhnewmix`, `lhood`) and the 600-row held-out Nemotron thinking test (`test`). The trained
   drafters' τ on the same rows come from TTSCMP P1 (drift-page rows) and LHTRAIN (test).

### Reuse and validation

- The loss and update are **vendored** from their repository (`tts_vendor.py`, Apache-2.0 notice): `lk_per_position`
  verbatim, `compute_loss`, position weights exp(−k/7), fp32 masters, `clip_grad_norm_(1.0)`, `torch.optim.Adam`,
  bf16 write-back; `fc` and `hidden_norm` get no gradient, as in theirs.
- **V0:** their unit tests pass in our install (15/15, 158/158, 124/124).
- **V2–V4** (`tests/test_parity.py`, in their venv): our loss equals theirs bit for bit (value and gradient, lk and
  kl); our block forward + context cache equals their float64 `reference_forward` (forward max rel 4.8e-7, all
  weight gradients 1.9e-6); five updates of our updater equal five `DFlashTTSState.step` calls **bit for bit**.
- **V5:** with lr = 0 the harness reproduces the base drafter's τ without bias (300 rows, Δτ +0.00025,
  95 % CI [−0.0028, +0.0032]; 98.7 % of anchors equal, the rest bf16 tie flips in both directions).
- **V6 / V7** (live calibration): __CALIB__
- **Fused Adam (deviation, then reverted):** to meet the deadline, 90 lhnewmix rows ran with
  `torch.optim.Adam(fused=True)`. V4f: with identical gradients its masters agree with foreach Adam to 2.5e-6 of the
  update (≤ 0.06 % of bf16 elements differ); on 12 rows its τ differs from the foreach run by −0.003 ± 0.012 per row.
  It measured no faster in the walk (the step is memory-bound), so all later rows use the authors' foreach Adam.
  Each row records its optimizer.

### Coverage (deadline)

__COVERAGE__

## Results

__RESULTS__

## Limitations

- One seed; TTS is deterministic given the answer, the trained drafters have one training seed each.
- Harness TTS uses *ref* targets (the target's logits on the answer) and teacher-forced answers that the base drafter's
  server produced, not TTS's own answers; the live runs cover the closed loop on their server, on 8 prompts per
  benchmark only.
- The τ grid scores anchors with the weights of the round that passes them; a server never drafts at most of these
  anchors. Walk AL (what a server would see) is recorded per row.
- Answers that hit the 32K cap are usually repetition loops, which TTS learns within the answer; results are given
  with and without them.
- A split cut by the deadline holds a pseudo-random subset (SHA-1 order of row ids); every comparison is paired on
  the rows TTS holds.
