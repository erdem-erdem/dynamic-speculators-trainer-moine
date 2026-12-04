# LHTRAIN TODO

## Track B (24K, no thinking; GPUs 0–1, now)
- [ ] B-prep: UltraBERT-150M prompt features (layers 12/18/24 mean, 2,304 dims) for the 24K train + 1,200 eval + 1,010 OOD prompts
- [ ] B-prep: target mean-pool summaries (layers 2–34 over all prompt tokens, 20,480 dims) from `activation-store-newmix24k`
- [ ] input-width support (`condition_layers` 3 for UltraBERT), summary-source config; unit tests
- [ ] B1 / B2 recipes (equal to the B0 recipe except the input); smoke 20 updates each
- [ ] train B1, B2 in parallel (4,000 updates)
- [ ] eval val / test / OOD v4; paired bootstrap vs B0 and static; reading controls → `reporting/dflash/FEAT24K.md`

## Track A (long horizon, thinking data)
- [ ] lift 8K limits (PLAN §2): bank sequence_length 40,960 + release `data.json` (HF re-push), token_budget 40,960, OOD context, study_inputs
- [ ] cut-point sampler (P ∈ {0, 256, 512, 1024, 2048}, c, loss on [c, c+P)); window-mean and last-token-at-c summaries
- [ ] online: prefix requests, multiple endpoints, /dev/shm shared dir
- [ ] refresh eval (stale KV primary, recompute), τ per 1,024-token bin, AUG, fixed-row view
- [ ] regression suite green
- [ ] raw eval store for thinking val / test / OOD v4 (≈ 0.74 TB)
- [ ] baselines: base, AMB-102K × P, static-102K on thinking test + OOD (base must reproduce the R0 drift)
- [ ] smoke: A1–A5 × 60 updates, 1 / 2 / 3 servers → s/update, data wait, peak memory
- [ ] train A1–A5, 1 epoch (5,556 updates)
- [ ] eval matrix arms × P, curves, CIs → `reporting/dflash/LHTRAIN.md`
