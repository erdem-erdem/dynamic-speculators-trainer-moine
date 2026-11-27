# BACKBONES: open items

Follows `PLAN.md` §6. Evidence for each tick: `PROGRESS.md`.

- [x] 1. Config fields: `backbone`, width, depth, heads, denoise steps and sigma (+ checkpointing, condition_layers, unembed_multiplier); contrastive weight, margin, microbatches. Defaults are omitted from the dump.
- [x] 2. `src/speculators/generator/backbones.py`: `TokenLoRAGenerator` plus 7 backbone classes (8 arms) and the `build_generator` factory.
- [x] 3. Factory wired into `study.py`, `engine.py`, `feedback_training.py`; `serving/bundle.py` refuses the new backbones.
- [x] 4. `diagnostic_groups()` and the branch in `diagnostics.py`; `controls.py` skips zbar/dbar for the new class.
- [x] 5. Cross-apply contrastive loss in `campaign_train.train_update` (uniform partner, PLAN §10 I-1), with logging.
- [x] 6. Unit tests (backbones, contrastive loss) and the existing generator suite.
- [x] 7. GPU smoke for all 9 configurations (round 2 after the readout-multiplier fix, PLAN §10 I-14); lr 1e-4 for all.
- [x] 8. Recipes in `examples/dflash-lora/backbones/` and matrices `backbones24k_*.yaml`; all 40 entries dry-run clean.
- [x] Analysis tooling: 10 arms in `newmix/analysis.py`; `dynamism.py`; `probes.py`; `analysis_queue.sh` (tested on smoke checkpoints, PROGRESS).
- [x] 9. Docs and commit.
- [x] 10. User's go (2026-11-26) → `queue_24k.sh`; all 10 runs complete 2026-11-27 12:06.
- [ ] Push to origin main: the provided GitHub token was refused (403); needs a token with write access.
- [x] After training: analyses for the 10 runs + 2 generator references (controls, dynamism, knockouts, probes), `newmix/analysis.py --resamples 5000`, export, `reporting/dflash/BACKBONES.md`, results page https://claude.ai/artifact/QAQ517RYbo36kNWMPdhstj.
- [ ] Readout-scale ablation M ×1/8 (prepared: `backbones/mlp_um8.yaml`; needs the user's go).
- [ ] GENDIAG loss-attribution snapshots (§7.5 per-group update ratios) were not run; the static/dynamic share is reported from the controls instead.
- [ ] Backbone Lab page (YTYDiDkrmU57dhbi4roFLh) still shows the proposal; the results live on the new page.

Postponed (user, 2026-11-26): D1 and D2 diffusion arms, which need a target bank (see `reporting/dflash/FUTURE_DIRECTIONS.md`).
