# NEWMIX TODO (living; see PLAN.md for the steps)

## Phase 1–2 — done (see PROGRESS.md)
- [x] stores (24K, 100K) filled + checked; eval sets; base evals; Nemotron cross-eval (XEVAL.md); eval tooling
- [x] 24K store public (@ dee6e7f1)
- [ ] 100K store public push — BLOCKED: HF public storage quota full (47,350 files committed @ a9bb9bd6, partial); resume when quota is freed (PROGRESS 2026-11-21)

## Phase 3 — user mandate 2026-11-20 (user away)
- [x] GPU 0: 24K static r64 → evals → HF (@ a0f26045)
- [x] GPU 1: 24K generator r64 → evals → HF (@ f88636ee)
- [x] 24K results (`reporting/dflash/NEWMIX.md`)
- [x] GPU 0: 100K static r64 → evals (02:38); [ ] HF push — BLOCKED (quota)
- [x] GPU 1: 100K generator r64 → evals (03:28); [ ] HF push — BLOCKED (quota)
- [x] Reading controls for the generators (own vs other-domain / average LoRA) after the 102K runs
- [x] 100K results, comparisons (vs base, gen vs static, 100K vs 24K, per domain, NEWMIX vs Nemotron 24K relative gains)
- [x] Final results artifact (https://claude.ai/artifact/MGQfFU1j2M2k8HKFNhtsuu; page v2, 11 datasets) — not yet rendered by a viewer

## Next (for the user to decide)
- [ ] High-rank static (r256/r512) on NEWMIX 102K — matched-parameter check of the +0.135 gap
- [ ] Seeds for the 102K pair
- [ ] Per-module generator
- [ ] Free HF public storage, then resume 102K store + model uploads
