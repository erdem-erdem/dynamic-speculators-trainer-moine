# LHTRAIN TODO

## Track B (24K, no thinking) — done 2026-12-05
- [x] B-prep: UltraBERT-150M prompt features and target mean-pool summaries (`scripts/dflash_port/feat24k/build_features.py`)
- [x] input-width support, summary-feature identity; unit tests
- [x] B1 / B2 recipes, smoke, training (4,000 updates each)
- [x] eval val / test / OOD v4; paired bootstrap vs B0 and static → `reporting/dflash/FEAT24K.md`
- [x] reading controls (controls.py) → FEAT24K.md
- [ ] GENDIAG stage probe (not run)
- [ ] HF push of B1/B2 (blocked: 403 under erdem-erdem with the cached login; waits for the user)

## Track A (long horizon, thinking data) — done 2026-12-05
- [x] lift 8K limits (PLAN §2)
- [x] cut-point release `t0001-cut-v1`; window-mean and last-token-at-c summaries; `summaries_upfront: false`;
      `anchor_basis: supervised`
- [x] online extraction, per-arm servers (A4/A5) and a shared one (A1–A3)
- [x] refresh eval (recompute + stale), τ per 1,024-token bin, AUG, fixed-row view, paired bootstrap
- [x] regression suite green
- [x] (eval store not needed: the refresh eval runs the target in-process)
- [x] baselines: base, AMB-102K × P, static-102K on thinking test + OOD
- [x] smoke, train A1–A5 (1 epoch, 5,556 updates)
- [x] eval matrix arms × P, stale, source controls (once / xrow / pos / cond) → `reporting/dflash/LHTRAIN.md`
- [ ] HF snapshots of A1–A5 (same 403 as Track B; waits for the user)
- [ ] open follow-ups (LHTRAIN.md "Limitations and open questions"): seeds, 2nd epoch, more c = 0 rows, live serving
      cost of refresh, phase-switched static adapters, pos/cond on AMB arms
