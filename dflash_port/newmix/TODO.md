# NEWMIX TODO (living; see PLAN.md for the steps)

## Phase 1–2 — done (see PROGRESS.md)
- [x] stores (24K, 100K) filled + checked; eval sets; base evals; Nemotron cross-eval (XEVAL.md); eval tooling
- [x] 24K store public (@ dee6e7f1)
- [ ] 100K store public push (queued after 24K) → record SHA

## Phase 3 — user mandate 2026-11-20 (user away)
- [x] GPU 0: 24K static r64 → evals → HF (@ a0f26045)
- [x] GPU 1: 24K generator r64 → evals → HF (@ f88636ee)
- [x] 24K results (`reporting/dflash/NEWMIX.md`)
- [ ] GPU 0: 100K static r64 → evals → HF push — training (17:32)
- [ ] GPU 1: 100K generator r64 → evals → HF push — training (17:43)
- [ ] Reading controls for the generators (own vs other-domain / average LoRA) after the 102K runs
- [ ] 100K results, comparisons (vs base, gen vs static, 100K vs 24K, per domain, NEWMIX vs Nemotron 24K relative gains)
- [ ] Final results artifact (visual; every figure explained) — NOT STARTED (session limit); run analysis.py first
