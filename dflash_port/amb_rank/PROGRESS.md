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
