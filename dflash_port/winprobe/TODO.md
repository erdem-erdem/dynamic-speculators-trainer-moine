# WINPROBE TODO

Status: [ ] open · [~] in progress · [x] done (with date). GPUs 4–7 only.

## Setup
- [x] UltraBERT-150M / 380M downloaded to `models/ultrabert-{150m,380m}`; remote code read (torch + transformers
      imports only); fill-mask → "Paris" for both; 32K forward 0.5 s / 12 GB (2026-12-03)
- [x] PLAN, TODO, PROGRESS (2026-12-03)
- [x] Parked ideas into `reporting/dflash/FUTURE_DIRECTIONS.md` §4; ROADMAP pointer

## Code (`scripts/dflash_port/winprobe/`)
- [x] `common.py`: row selection (dedupe, 200/domain), windows, pooling, metrics M1–M7
- [x] `sae.py`: TopK SAE (+ AuxK), standardizer
- [x] `extract_target.py`: T / T-aux features (uses `drift.target_states`; existence check 0 mismatches)
- [x] `extract_ultrabert.py`: win / ctx modes, layers 12/18/24, span-text check
- [x] `train_sae.py`: streaming training, quality gate (FVU, dead, ΔCE)
- [x] `extract_sae.py`: S and S-rand features
- [x] `analyze.py`: tables, CSV, summary.json
- [x] `compare.py` (paired contrasts), `whiten_check.py` (post hoc)
- [x] Unit tests `tests/unit/scripts/test_winprobe.py` pass (20, 2026-12-03)

## Runs
- [x] Select rows → `rows.parquet`, `windows.parquet` (text check 800/800)
- [x] Target features (GPUs 4–7)
- [x] UltraBERT features (2 models × 2 modes)
- [x] SAE training L18, L34 × 2×, 4× + gate: L34 pass, L18 fail on FVU by 0.003–0.026 (CE recovered 94–95 %)
- [x] SAE features (GPUs 4–7)
- [x] Analysis without the MLP (T, U, S); superseded by the final run
- [x] Bonus MLP up-projection: `sae.MLPUp`, `train_sae.py --kind mlp`, `extract_sae.py --kind mlp`, analyze `M`
      family, unit test (19 pass), GPU 3 smoke (2026-12-03)
- [x] MLP training L18, L34 at 2× (GPU 3, lr 10⁻³) + gate: both pass (FVU 0.011 / 0.018)
- [x] MLP features (GPUs 4–7)
- [x] Final analysis with all families (T, U, S, M) + paired contrasts (2026-12-03)
- [x] Post-hoc whitened retrieval (GPU 4), decided after the MLP result (2026-12-03)

## Write-up
- [x] `reporting/dflash/WINPROBE.md` (2026-12-03)
- [x] PROGRESS, ROADMAP, AGENTS.md pointer; local commit (2026-12-03)
