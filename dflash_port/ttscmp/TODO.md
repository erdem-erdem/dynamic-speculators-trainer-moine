# TTSCMP TODO (plan: PLAN.md)

- [x] P0 LHTRAIN artifact published (https://claude.ai/artifact/TLdw3mHpH3AZWXvjKSUD9z)
- [x] P0 examine: drift page data (NEWMIX 2,210 rows; Nemotron pilot = Track A train prompts → held-out test instead), TTS paper + repo
- [x] P0 PLAN / TODO / PROGRESS
- [ ] P1 refresh_eval split for the drift-page rows (`evals_think`); evaluate base + 7 models (P 0/256) on 8 GPUs
- [ ] P2 TTS harness (stale cache, serving walk, grid scoring); checks: lr=0 ≡ base grid τ, lk loss vs independent
- [ ] P3 TTS vs paper on OOD AIME25 + LCB (relative AL gain, length trend)
- [ ] P4 TTS full runs: thinking test, OOD v4 (release), drift-page 2,210 rows
- [ ] P5 analysis + drift page (model selector, TTS green-yellow dotted) + LHTRAIN page; republish both; `reporting/dflash/TTSCMP.md`
- [ ] P6 optional: TTS-LoRA, TTS on A2/A5, live SGLang check
