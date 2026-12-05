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
