# AMB rank sweep — progress (commands, numbers, paths)

## 2026-12-01

- Box: 8 × H100 80 GB (idle at start), cgroup 1 TiB RAM, BeeGFS 25 TB free. 100K store already local
  (`output/dflash-lora/activation-store-newmix100k`). git installed (`apt-get install git`, 2.34.1).
- Credentials: W&B key and the erdem-erdem HF token are passed by environment only; `~/.cache/huggingface/token`
  (account `bysra`) left untouched (user). No git push (user); local commits as erdem-erdem.
- Recipes (commit 8eb5c84): `examples/dflash-lora/amb_rank/amb_r<r>_100k.yaml`, `training_recipe_kl_r<r>.yaml`,
  `matrices/amb_rank_r<r>.yaml`, r ∈ {4, 8, 16, 32, 128, 256, 512, 1024}; r2048 eliminated by the user.
  Diff vs r64: training recipe only `lora.rank/alpha`; run recipe only name, repo_id, training_recipe, and later
  `online.ram_cache_gib: 72` (r64: 120; host budget for 8 parallel runs; enters the configuration digest, not the data order).
- Dry runs (`/workspace/yusuf/runs/amb_rank/dry/`): all 32 entries (train/eval/test/OOD × 8) `"unresolved": []`;
  resolved train configs differ from r64 only in name, repo, paths, training-recipe path and digest.

### Smoke round 1 (40 updates, GENDIAG interval 20)
- First launch: all 8 crashed in torch.compile: Triton cache symlink target `/var/cache/dflash-triton` missing after
  the container restart (run_lane.sh recreates it; direct run_arm calls do not). Fixed with `mkdir -p`.
- r4–r256 passed; **r512 and r1024 ran out of GPU memory in the GENDIAG probe**, not in training: for a core generator
  the probe materialised per-row factors (A, B·M) — 133,120·r floats per row × 96 probe rows (≈ 52 GB at r1024).

### Instrumentation changes (observation only; run identity unchanged)
- `diagnostics.py`: AMB probe computed from r×r products (`core_probe_grams`: <B M_i, B M_j> = <M_i, BᵀB M_j>,
  <ΔW_i, ΔW_j> = s²<M_i, BᵀB M_j AAᵀ>); adds an `M` spread entry; equal to the explicit-factor computation (unit test).
- `GENDIAG_TRAJECTORY=1`: per-update, per parameter group, float64 sums written per 250-update window
  (`{"kind": "window"}` in diag.jsonl): in-batch Σ g_t·Δθ_t, next-batch Σ g_{t+1}·Δθ_t (trapezoid = their mean:
  loss-change allocation along the real path, for "which part lowered the loss"), window mean of ‖Δθ‖/‖θ‖ (for "is
  the reading side starved"), Σ‖g‖², Σ‖Δθ‖², peak CUDA memory. Costs one float32 generator-sized buffer;
  optimizer step +0.13 s at r1024, +0.02 s at r4.
- Snapshots at every validation point (100, 250, 500, …, 17000), so test/OOD can be evaluated at the
  best-validation update and ρ / PR / wrong-input measured over training (r1024 ≈ 2.6 GB per snapshot).
- Tests: `test_gendiag.py` (+2: core Grams vs explicit factors; trajectory windows leave checkpoint/history unchanged).

### Smoke round 2 (100 updates, validation 0/50/100, probe at 50/100, trajectory on, RAM cache 72 GiB, all 8 in parallel)

| r | mean s/update | peak GPU alloc / reserved GiB | val @0 / 50 / 100 | checkpoint GiB | est. hours (train + evals) |
|---|---|---|---|---|---|
| 4 | 2.31 | 15.0 / 18.6 | 0.44469 / 0.44480 / 0.44903 | 0.1 | 11.9 |
| 8 | 2.35 | 15.1 / 18.7 | 0.44469 / 0.44474 / 0.44929 | 0.1 | 12.1 |
| 16 | 2.36 | 15.2 / 18.7 | 0.44469 / 0.44500 / 0.44959 | 0.1 | 12.1 |
| 32 | 2.35 | 15.5 / 18.7 | 0.44469 / 0.44616 / 0.44968 | 0.1 | 12.1 |
| 128 | 2.36 | 17.2 / 20.1 | 0.44469 / 0.44857 / 0.44943 | 0.3 | 12.1 |
| 256 | 2.40 | 19.9 / 22.1 | 0.44469 / 0.44862 / 0.44987 | 0.8 | 12.3 |
| 512 | 2.54 | 26.5 / 32.7 | 0.44469 / 0.44824 / 0.44942 | 2.3 | 12.9 |
| 1024 | 2.81 | 44.7 / 55.7 | 0.44469 / 0.44883 / 0.44829 | 7.6 | 14.3 |

Update-0 validation equals the base value (0.44469) for every rank; losses finite. Host: RSS ≈ 96 GiB per run (cache
at its 72 GiB cap), cgroup anon peak 779 / 1024 GiB. Validation ≈ 40 s (600 rows) after the first. Estimate =
17,000 × mean s/update + 34 validations + checkpoint saves + startup + ≈ 0.25 h evals (r64 reference: train 10.55 h
alone on its GPU; eval 0.14 h, test 0.03 h, OOD 0.03 h). Smoke outputs: `/workspace/yusuf/runs/amb_rank/smoke/`.

### Launch (12:19 UTC)
- `WANDB_API_KEY=… HF_TOKEN=… scripts/dflash_port/amb_rank/launch.sh` (commit 89db57f); lanes in
  `/workspace/yusuf/runs/amb_rank/lanes/`, GENDIAG in `/workspace/yusuf/runs/amb_rank/gendiag/r<r>/`, runs in
  `/workspace/yusuf/runs/dflash/newmix100k/newmix100k-amb-attn-r<r>-3ep-kl-pt256/`. W&B project dyn-spec-dflash-v1.
- At update 500 (all 8): 2.14–2.23 s/update (r4–r256), 2.34 (r512), 2.65 (r1024); training ends ≈ 22:30–23:00
  UTC (r1024 ≈ 01:00 UTC, 2026-12-02), then ≈ 15 min evals.
- Commit 773fc42: AMB's static A kept once on the host and Gram via <B_i, B_j·AAᵀ> (eval similarity, controls,
  posthoc). Without it the r1024 eval stage would hold ≈ 327 GB of per-row A copies. Checked on the r1024 smoke:
  eval reload 0.44830 vs training 0.44829; similarity 600 rows OK; controls (600 rows) 16 min; posthoc (r128) 7.5 min.
  Host anon peaked 956–957 GiB while those smoke analyses ran beside the 8 lanes: analyses wait for each lane's end.
- Unit tests: 994 passed, 10 skipped, 9 failed — all pre-existing/environmental (5 `modal`, 3 analysis24k `common`
  module clash in combined runs (pass alone), 1 activation-cache LRU test that fails at 2947bf8 too).
- Analysis queue (`scripts/dflash_port/amb_rank/analysis_queue.sh`, log `/workspace/yusuf/runs/amb_rank/analysis/`):
  per rank after its lane: controls (600 val rows) + posthoc; AMB r64 posthoc on GPU 0 after r4.

### Waiting on the lanes (15:00–16:00 UTC)
- At 15:06 UTC: r4–r512 at update ≈ 4,230, r1024 at 3,500; ≈ 2.37 s/update (r4–r512) and 2.86 (r1024) averaged
  since launch → training ends ≈ 23:30 UTC (r1024 ≈ 02:00 UTC, 2026-12-02).
- Live GENDIAG check (r4 / r128 / r1024): probes and trajectory windows finite and populated; ρ (pooled, probe) rises
  with training; the writing share of the first-order loss drop grows with r; reading/writing relative step 0.2–0.45.
- `bestval_eval.sh RECIPE UPDATE GPU`: test + OOD at a GENDIAG snapshot through `run_arm --checkpoint-from` on a
  pseudo run root (symlinks; snapshot keys = checkpoint keys, checked); outputs in `/workspace/yusuf/runs/amb_rank/bestval/`.
  Dry run on AMB r64: equality checks pass, `"unresolved": []`.
- `bestval_queue.sh` (running; log `analysis/bestval_queue.log`): per rank after its posthoc; plus a path check that
  AMB r64's final checkpoint via the same route reproduces its test τ.
- `aggregate.py`: live mode (curves + GENDIAG for running arms), best-validation entries with paired CIs vs final and vs
  static r64. `build_page.py` + `reporting/dflash/pages/amb_rank/template.html`: the page (checked headless with mock
  post-hoc data: no script errors, no horizontal overflow at 400 px).

## Finished (2026-12-02)

- Lanes done: r4 23:14, r8 23:17, r128 23:17, r16 23:18, r32 23:21, r256 23:36 (2026-12-01), r512 00:15, r1024 02:21 UTC.
  Train hours: 10.63 / 10.69 / 10.71 / 10.74 / 10.69 / 10.92 / 11.58 / 13.57 (r4 … r1024). All HF pushes OK (private).
- Analysis queue (controls + posthoc, plus posthoc for AMB r64) done 03:00; best-validation queue done 03:13.
  - Best ≠ final for r4, r8, r128, r256, r512, r1024; at the snapshots, test τ changes ≤ ±0.004, except r256 −0.012.
  - Path check: AMB r64 final checkpoint via the snapshot route, test 6.2168 vs 6.2184 published (eval noise ≈ 0.002).
- Fixes: `aggregate.py` now also catches IndexError for in-progress arms (a run with eval but no test record yet), and
  adds adjacent-rank paired CIs (`adjacent`).
- `push_analysis.py` added `analysis/` (diag.jsonl, controls, posthoc, best-val records) to each HF repo; the token
  comes from the environment of the running lane only, and `~/.cache/huggingface/token` is untouched.
- Result: test τ is monotone in r up to r256, r512 +0.009 (n.s.), r1024 +0.000; r512/r1024 test 6.272 (+0.135 vs static,
  +0.054 vs AMB r64). Report `reporting/dflash/AMB_RANK.md`; page https://claude.ai/artifact/E1JJncCzaN1juggdxmj81r.
