# NEWMIX cross-evaluation: Nemotron-trained checkpoints on the new evaluation sets (2026-11-20)

**Why:** the user chose two ways of comparing with the Nemotron runs:
- matched configurations;
- the earlier Nemotron checkpoints evaluated on the new sets.

This file is the second one. It also serves as the reference for the planned new-data 24K runs: the new-data static
LoRA and generator have to beat these numbers on the same rows.

**How:**
- `scripts/dflash_port/newmix/xeval_old_checkpoints.sh 0` (GPU 0, 13:54–15:00); recipes in
  `examples/dflash-lora/newmix/xeval/`; `run_arm.py --checkpoint-from` checks that 15 arm / architecture / LoRA /
  drafter settings match the old run before loading.
- Rows:
  - new test set (main): 100 rows per category, 600 in total;
  - OOD v4: 1,010 rows.
- Base drafter on the same rows: `newmix24k` base evaluations.
- Confidence intervals: paired bootstrap, 10,000 resamples, stratified by category.
- Full tables: `output/dflash-lora/newmix/xeval_tables/vs_base_{test,ood}.md`.
- Runs: `/workspace/yusuf/runs/dflash/newmix-xeval/`.

## τ, category mean (Δ vs base, 95 % CI)

| Checkpoint (Nemotron data) | New test τ | Δ vs base | OOD v4 τ | Δ vs base |
|---|---:|---|---:|---|
| base drafter | 5.859 | — | 6.161 | — |
| MIX24K static r32 (24K, 3 ep) | 6.036 | +0.177 [+0.158, +0.196] | 6.336 | +0.175 [+0.158, +0.191] |
| MIX24K generator r32, per-module heads, 1.1B | 6.042 | +0.183 [+0.161, +0.205] | 6.336 | +0.175 [+0.153, +0.197] |
| ABL24K static r64 (24K, 2 ep) | 6.041 | +0.182 [+0.160, +0.206] | 6.342 | +0.181 |
| ABL24K generator r64, shared heads, 0.45B | 6.041 | +0.182 | 6.349 | +0.188 |
| MIX100K static r512 (100K, 3 ep) | **6.106** | +0.247 | **6.412** | +0.251 |
| MIX100K generator r64, shared heads, 0.45B | 6.081 | +0.222 | 6.387 | +0.226 |

The CIs not shown are in the tables file.

**Generator − its matched static:**

| Pair | Test | OOD v4 |
|---|---|---|
| MIX24K r32 | +0.006 [−0.006, +0.017] | +0.000 [−0.017, +0.017] |
| ABL24K r64 | −0.001 [−0.013, +0.011] | +0.007 [−0.008, +0.022] |
| MIX100K r64 vs r512 | −0.025 [−0.037, −0.013] | −0.025 [−0.040, −0.008] |

**Per category (test τ):**

| | math | code | chat | science | roleplay | formal |
|---|---:|---:|---:|---:|---:|---:|
| base | 9.12 | 7.73 | 3.47 | 5.56 | 2.55 | 6.72 |
| MIX100K static r512 | 9.43 | 8.08 | 3.61 | 5.83 | 2.64 | 7.06 |

Gains are smallest on role-play (+0.06 to +0.09) and chat (+0.10 to +0.13), the domains the Nemotron data does not
cover.

## Reading

- **Nemotron-trained adapters transfer to the new data.** Every checkpoint gains +0.18 to +0.25 τ over base on the
  new test set and on OOD v4, and every interval excludes zero. That is less than they gained on Nemotron rows
  (MIX100K static r512: +0.29 on the Nemotron test).
- **Generator vs static on new data repeats the Nemotron result:** a tie at 24K (r32, r64) and the static ahead at
  100K (r512 vs r64). Under this conditioning the generator's per-prompt LoRA does not help on unseen domains either.
- **Reference for the new-data runs:** the 24K static r64 and generator r64 trained on the new data should be judged
  against base (5.859 / 6.161) and against these transfer numbers. ABL24K r64 (6.041 / 6.342–6.349) is the
  rank-matched 24K reference; MIX100K static r512 (6.106 / 6.412) is the strongest.
- **Caveat:** single seed per arm; the eval sets are fixed. The MIX24K and ABL24K checkpoints were trained 3 and 2
  epochs respectively.
