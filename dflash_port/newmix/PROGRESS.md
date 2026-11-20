# NEWMIX progress (living log; newest last)

## 2026-11-20

- **Request** (see PLAN.md): delete the Nemotron 100K store; fill 24K and 100K stores from the new dataset with equal
  rows per domain; push to HF; then wait for training go.
- **How the old stores were built (read):** rows come from trajectory releases (`azeeer/eagle3-qwen3-8b-trajectories-v1`,
  release `r0002-100k`; local mirror `datasets/eagle3-qwen3-8b-trajectories-v1`): per category `data.json` (manifest:
  subsets of 1,000 train + 100 validation rows, pinned revisions) and `<cat>-NNNNN/{train,validation}.parquet` with
  `input_ids` = chat-templated prompt + Qwen3-8B response (ends with `<|im_end|>`), `loss_mask` on the response.
  r0001/r0002 sampling: T 0.7, top-p 0.8, top-k 20, seed 0, max 4,096 tokens, prompt truncated at 4,096, thinking off.
  The store fill (`scripts/dflash_port/fill_store.sh`) resolves a recipe, starts the vLLM extractor and extracts the
  recipe's train rows and stored eval rows. The 4 categories were hard-coded (`DOMAINS`, bank `Literal`).
- **Deleted** `output/dflash-lora/activation-store-mix100k` (6.3 TB, 101,000 rows + OOD v3; never pushed to HF, so
  the deletion is final). Kept its `fills/`, `provenance/`, `extractor.json`, `identity.json` in
  `output/dflash-lora/deleted-store-records/activation-store-mix100k/` (15 KB) so the MIX100K runs stay traceable.
- **Code (uncommitted, tests pending):** `CampaignConfig.categories` (default: the 4 Nemotron categories; must be
  unique and include `math`) replaces `DOMAINS` in `campaign_inputs`, `local_campaign`, `structure_study`,
  `validation_sampling`, `campaign.job_config`; bank `Dataset.category` also accepts `science`, `roleplay`, `formal`.
  Lint: no new findings.
- **User (interrupting):** choose decoding from a check: greedy on 1,000 diverse prompts; greedy if the model does not
  loop, temperature sampling if it does. Document everything in plan / progress / todo files. → This folder created.
- **Decoding check started** (10:59 container time): `scripts/dflash_port/newmix/decoding_check.{py,sh}`. 1,000 prompts
  sampled (seed 20261120) from the store candidate pool (per domain the first 17,000 train rows by `sample_order`;
  formal equal thirds): chat/code/formal/math 167, roleplay/science 166; all sub-domains present. Greedy on GPU 0,
  r0001 sampling on GPU 1, same prompts. Output `output/dflash-lora/newmix/decoding-check/`.
  **Decision rule fixed before the results:** greedy if its loop rate (hit the token cap inside a verbatim cycle) is
  ≤ 1 % overall and ≤ 3 % in every category; otherwise sampling.
- **Release membership built** (`scripts/dflash_port/newmix/build_release.py select --release n0001-102k`):
  6 categories × 17 subsets × (1,000 train + 50 held-out) = 102,000 train + 5,100 held-out rows. Held-out rows of
  subsets 1 and 3 come from the dataset's test split, the rest from its validation split. Formal: SQL 5,667 /
  Lean 5,667 / TikZ 5,666 train. Evaluation sets will be subsets {0, 2} (validation, 100 / category) and {1, 3}
  (test, 100 / category). Validation part per subset is 50 (`expected_validation_examples: 50`) to avoid generating
  unused held-out responses.
- **Regression suite** for the `categories` refactor running in the background (`/workspace/yusuf/runs/newmix/t1_categories.log`).
- **Decoding check result → sampling** (`DECODING_CHECK.md`): greedy loops 2.2 % (math 6.6 %, formal 4.2 %; Lean 11.8 %,
  geometry 12.2 %) vs sampling 0.7 %; greedy fails the pre-set rule. Stores use the r0001 sampling (T 0.7, top-p 0.8,
  top-k 20, seed 0). Each arm took ≈ 2 min per 1,000 prompts on one H100 → full release ≈ 2 h on two GPUs.
- **Responses started** for `n0001-102k` (107,100 prompts), 2 shards (GPU 0: rows with even index, GPU 1: odd),
  `scripts/dflash_port/newmix/generate_responses.sh`; logs `/workspace/yusuf/runs/newmix/responses_s{0,1}.log`;
  resumable per 2,000-row chunk.
- **Regression suite** (categories refactor; `/workspace/yusuf/runs/newmix/t1_categories.log`): 1,075 passed / 10 skipped
  / 8 failed = the 5 known `modal` failures + 3 in `test_validation_sampling.py` (its config stub has no
  `categories`). Fixed with a fallback to the 4 Nemotron categories; those 3 pass, related structure / pool tests pass.
- **More code:** `structure_study.SUBSET_NAME` accepts the new category names; `make_eval_splits.py --trajectories ROOT`
  (default unchanged) and per-category counts derived from the subset names.
- **Recipes** `examples/dflash-lora/newmix/`: `trajectory_recipe.yaml`, `training_recipe.yaml` (mix24k KL + D-PACE with
  the new dataset / release; arm ranks set later), `store_24k.yaml`, `store_100k.yaml` (fill only; pools of 4 and 17
  subsets per category; eval subsets {0,2} / {1,3}; `categories`, `expected_validation_examples: 50`). The trajectory
  revision is a placeholder until the release is pushed to `erdem-erdem/dyn-spec-qwen3-8b-trajectories-v2`.
- **Responses:** first 2,000-row chunks in ≈ 5.3 min per GPU; ETA ≈ 2.3 h (≈ 12:45 container time).
