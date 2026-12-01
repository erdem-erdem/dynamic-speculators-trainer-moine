# AMB rank sweep — plan and decisions (2026-12-01)

Brief: `AGENT_PROMPT.md` (user, 2026-12-01). Question: how do AMB (core-matrix generator, ΔW = (α/r)·B·M(x)·A)
quality, size and cost scale with the LoRA rank r on NEWMIX 102K (3 epochs, 17,000 updates)?

## Arms (one per H100, 8 in parallel)

| GPU | r | α | recipe | matrix |
|---|---|---|---|---|
| 0 | 4 | 8 | `examples/dflash-lora/amb_rank/amb_r4_100k.yaml` | `matrices/amb_rank_r4.yaml` |
| 1 | 8 | 16 | `amb_r8_100k.yaml` | `amb_rank_r8.yaml` |
| 2 | 16 | 32 | `amb_r16_100k.yaml` | `amb_rank_r16.yaml` |
| 3 | 32 | 64 | `amb_r32_100k.yaml` | `amb_rank_r32.yaml` |
| 4 | 128 | 256 | `amb_r128_100k.yaml` | `amb_rank_r128.yaml` |
| 5 | 256 | 512 | `amb_r256_100k.yaml` | `amb_rank_r256.yaml` |
| 6 | 512 | 1024 | `amb_r512_100k.yaml` | `amb_rank_r512.yaml` |
| 7 | 1024 | 2048 | `amb_r1024_100k.yaml` | `amb_rank_r1024.yaml` |

References (not rerun): AMB r64 and static r64 on NEWMIX 102K (`/workspace/yusuf/runs/dflash/newmix100k/`).

## Decisions

1. **r = 2048 eliminated (user, 2026-12-01).** The 8 slots are r 4–1024 without 64; r4 takes the slot the brief
   reserved for r2048. The user requires all 8 to be runnable and wants hours per run.
2. **α/r = 2** for every rank. Training recipes `amb_rank/training_recipe_kl_r<r>.yaml` are copies of
   `newmix/training_recipe_kl_r64.yaml`; only `lora.rank` / `lora.alpha` (and a header comment) differ.
3. Run recipes are copies of `newmix/amb_r64_100k.yaml`; only `name`, `repo_id` and `training_recipe` differ (diffed).
4. **Data: 100K store** (`output/dflash-lora/activation-store-newmix100k`, already on local disk), user-confirmed.
5. **RAM cache**: the host cgroup is 1 TiB for 8 runs; `online.ram_cache_gib` is set per run from the smoke's measured
   RSS (see PROGRESS). It enters `configuration_digest` (run_arm.py), so the digest differs from r64 for that reason
   too; it does not change the data order or the results (cache only).
6. **HF**: lanes run `--no-hub`; final publish by `push_matrix.py --visibility private`. The existing
   `~/.cache/huggingface/token` (another account) is not overwritten; the erdem-erdem token is passed as `HF_TOKEN`
   in the environment of lanes and publish processes only. No push to git (user); local commits as erdem-erdem.
7. GENDIAG on in every lane (`GENDIAG_INTERVAL=250`, snapshots 250,1000,2500,5000,8500,12500,17000), own dir per run.
8. Analysis per rank: reading controls (`gendiag/controls.py`), "Where the learning went" (`backbones/posthoc_dynamics.py`:
   ρ, participation ratio, wrong-input losses, path-integral loss attribution, reading/writing update ratios),
   `compare_arms.py` CIs vs AMB r64 and static r64 on validation, test and OOD v4.
