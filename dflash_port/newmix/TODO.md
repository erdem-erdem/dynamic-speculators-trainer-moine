# NEWMIX TODO (living; see PLAN.md for the steps)

## Phase 1–2 — done (see PROGRESS.md)
- [x] stores (24K, 100K) filled + checked; eval sets; base evals; Nemotron cross-eval (XEVAL.md); eval tooling
- [ ] 24K store public push (retry loop running) → record SHA
- [ ] 100K store public push (queued after 24K) → record SHA

## Phase 3 — user mandate 2026-11-20 (user away)
- [ ] GPU 0: 24K static r64 → eval / test / OOD v4 → HF push — training (15:09)
- [ ] GPU 1: 24K generator r64 → eval / test / OOD v4 → HF push — training (15:09)
- [ ] 24K results report (`reporting/dflash/NEWMIX.md` §24K), commit
- [ ] GPU 0: 100K static r64 → evals → HF push
- [ ] GPU 1: 100K generator r64 → evals → HF push
- [ ] 100K results, comparisons (vs base, gen vs static, 100K vs 24K, per domain, NEWMIX vs Nemotron 24K relative gains)
- [ ] Final results artifact (visual; every figure explained) — NOT STARTED (session limit); run analysis.py first
