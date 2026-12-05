# TTSCMP PROGRESS

- 2026-12-05 05:20 UTC: LHTRAIN page published: https://claude.ai/artifact/TLdw3mHpH3AZWXvjKSUD9z
  (`reporting/dflash/pages/lhtrain/`, `scripts/dflash_port/lhtrain/build_page.py`).
- 05:30 UTC: examined the drift page and TTS (PLAN §1–2). TTS repo cloned read-only to
  `/workspace/yusuf/dyn-spec/external/tts/{repo,paper.pdf}` (not run). Nemotron pilot prompts: 2,393 / 2,393 in the
  Track A train set. Drift-page OOD answers ≠ release OOD answers (same prompts, 16 / 1,010 identical answers).
- 05:24 UTC: P1 started: `scripts/dflash_port/ttscmp/eval_drift_rows.sh` (8 models × lhnewmix/lhood, recompute, P 0/256,
  8 GPUs). Logs in `output/dflash-lora/ttscmp/logs/`.
- 05:35–06:05 UTC: **first-hand reading** of the TTS paper (all 31 pages) and the repo. Earlier, the repo was read
  mostly through a subagent. Findings now confirmed in the code:
  - The bs = 1 protocol that produced Table 1 is full-weight, S = 1, lr 1e-5, loss `lk`.
    - Sources: `run_bs1.py` defaults, `README.md`, server defaults in `DFLASH_TTS_DESIGN.md`.
    - The paper's Algorithm 1 says KL + λ KL(q_t‖q) and LK only for EAGLE-3. We follow the code (PLAN §2.3).
  - Loss details (`dflash_tts.py` `compute_loss`):
    - Draft positions 1..15 pair with target verify rows 0..14 of the **drafted** block.
    - Weights exp(−k/7), normalised; no acceptance mask; fp32 softmaxes.
  - Update (`_backward_and_step`): backward, then fp32 masters, `clip_grad_norm_(1.0)`, `torch.optim.Adam(lr)`,
    write back to bf16. `fc` and `hidden_norm` get no gradient.
  - Lifecycle: context K/V are stale (appended before the update of the round); reset at every prefill.
  - Batched LoRA runs use `kl` with λ 0.9, where `kl` = λ KL(p‖q) + (1−λ) CE(q, argmax q).
  - `--speculative-accept-log-dir` plus `examples/tts/accept_length_curve.py` give AL by output length. Their tests
    hold an independent float64 DFlash block forward (`reference_forward`), usable as our oracle.
- 06:05 UTC: **PLAN rewritten around reuse:**
  - Their server unchanged: live ground truth, V1, Fig. 5 on our hardware.
  - Their loss vendored.
  - Their tests and reference as oracles (V0, V2–V4).
  - Our harness calibrated against live accept logs (V6/V7).
  - Detailed TODO.
- 05:40–06:05 UTC: P2 install of their fork into `external/tts/venv`:
  - The first try failed: the `sglang-grpc` Rust extension needs a Rust compiler.
  - The failed build left `python/build` and `python/sglang.egg-info` in the clone. Both are git-ignored, created by
    me, and removed; the clone is clean (`git status` empty).
  - Second try: a `git archive` copy (`external/tts/build_src`) with only the Rust ext stanza removed
    (`external/tts/logs/build_src_pyproject.diff`). That extension serves only `--grpc-mode`.
- 06:10 UTC: P2 install done.
  - A second blocker: unpinned `kernels` resolved to 0.19.1, which rejects transformers 5.6's `LayerRepository(...)`
    at import. Fixed with `kernels==0.12.3`, which also needs a repo-side note.
  - The venv now imports `sglang 0.5.12+tts` (torch 2.11.0+cu130).
  - Install logs: `external/tts/logs/install{,2,3}.log`.
- 06:20 UTC: **V0 passed.** All of the authors' TTS unit tests pass in our install:

  | Test | Passed |
  |---|---|
  | `test_tts_loss` | 15 / 15 |
  | `test_dflash_tts` | 158 / 158 |
  | `test_dflash_block_forward` | 124 / 124 |

  Logs are in `output/dflash-lora/ttscmp/tests/`. `-I` must not be used: the tests import a sibling module.
- 06:25 UTC: P4 code written:
  - `scripts/dflash_port/ttscmp/tts_vendor.py`: vendored from bee77c8 with the Apache-2.0 notice.
    - `lk_per_position` verbatim.
    - `compute_loss` (tp = 1 branch), `position_weights`.
    - `TTSUpdater`: fp32 masters, `clip_grad_norm_`, `torch.optim.Adam`, write-back, reset; their
      `_backward_and_step` made synchronous.
  - `scripts/dflash_port/ttscmp/tts_harness.py`:
    - `ContextCache` (stale, per layer), `block_hidden` (follows `DFlashBlockForward.block_hidden`).
    - Serving walk, grid τ + walk AL.
    - Outputs in the `refresh_eval.py` record format; `merge` reused.
- 06:30 UTC: **V2–V4 passed** (`scripts/dflash_port/ttscmp/tests/test_parity.py`, run in the authors' venv):
  - V2: the vendored loss equals `DFlashTTSState.compute_loss`, bit-equal in value and gradient, for lk and kl.
  - V3: `block_hidden` + `ContextCache` vs the authors' float64 `reference_forward` (copied; their test #1 ties it to
    `DFlashBlockForward`):
    - forward: max rel 4.8e-7;
    - gradients of all block weights: max rel 1.9e-6;
    - cache K/V: max rel 2e-7;
    - no gradient to fc / hidden_norm.
  - V4: five `TTSUpdater` steps equal five `DFlashTTSState.step` calls on a bf16 toy drafter with fp32 masters:
    weights **bit-equal after every step**. lr = 0 leaves the weights bit-equal, and reset restores them bit-exactly.
- 06:35 UTC: cost profile on the real drafter (965 M trainable parameters; H100):
  - The forward with a 16K cache is ≈ 6 ms (CPU-launch bound).
  - The forward + backward is ≈ 15 ms.
  - The step costs ≈ 35 ms: foreach Adam ≈ 25 ms (the authors' optimizer; fused would be 12 ms, but we keep theirs),
    gradient cast 6 ms, clip 5 ms, write-back 2 ms.
  - So ≈ 55 ms per round.
  - Answer tokens: drift-page rows 10.5 M, thinking test 5.1 M, OOD 4.3 M. That gives ≈ 40 GPU-h for the drift-page
    rows and ≈ 38 for test + OOD, less as TTS raises τ.
