# BACKBONES: open items

Follows `PLAN.md` §6. Nothing is started.

- [ ] 1. Config fields: `backbone`, width, depth, heads, denoise steps and sigma; contrastive weight, margin, microbatches. Defaults are omitted from the dump.
- [ ] 2. `src/speculators/generator/backbones.py`: `TokenLoRAGenerator` plus 7 backbones and the `build_generator` factory.
- [ ] 3. Wire the factory into `study.py`, `engine.py`, `feedback_training.py` and `serving/bundle.py`. Serving refuses the new backbones.
- [ ] 4. `diagnostic_groups()` and the branch in `diagnostics.py`; `controls.py` skips zbar/dbar for the new class.
- [ ] 5. Cross-apply contrastive loss in `campaign_train.train_update`, with logging.
- [ ] 6. Unit tests (backbones, contrastive loss) and the existing generator suite.
- [ ] 7. GPU smoke for all 9 configurations; choose the learning rate per arm; record memory, speed and parameter counts.
- [ ] 8. Recipes in `examples/dflash-lora/backbones/` and matrices `backbones24k_*.yaml`; dry-run every entry.
- [ ] 9. Docs and commit.
- [ ] 10. Ask the user before the 10 trainings.
- [ ] After training: run the evaluation and analysis protocol (`PLAN.md` §7), write `reporting/dflash/BACKBONES.md`, update the Backbone Lab page.

Postponed (user, 2026-11-26): D1 and D2 diffusion arms, which need a target bank (see `reporting/dflash/FUTURE_DIRECTIONS.md`).
