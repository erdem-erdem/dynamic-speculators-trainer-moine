You are curating a new English prompt dataset. Work only in
`/workspace/yusuf/dyn-spec/dynamic-speculators-trainer/new_training_resources/`.

1. Read `new_training_resources/README.md` (paths, environment, git rules, scope), then the whole
   `new_training_resources/PROMPT_DATASET_GUIDE.md`. The guide is the source of truth for what to build: a ≈ 1M-row,
   6-domain English prompt dataset (500K variant via one config value), with `domain` / `sub_domain` labels, train /
   validation / test splits and a `sample_order` column for nested subsets.
2. Ignore the repo's DFlash/generator work (AGENTS.md, `dflash_port/`, `reporting/`). It is not part of this task. Do not
   edit anything outside `new_training_resources/`, and do not run GPU jobs.
3. Work in stages (guide §10): inspect every source first and record the VERIFY items in `DECISIONS.md`; test on ~1,000
   rows per source before full runs; log row counts after every filter; keep every stage resumable.
4. Stop and ask me on the guide's §12 conditions (gated or login-only source, a missing column with no clear equivalent,
   a domain that the fallbacks cannot fill, newly found Nemotron or CodeAlpaca lineage), and before changing any quota,
   source list or decision in guide §4.
5. Commit locally at each checkpoint (never data or caches; never push). Keep `DECISIONS.md` current as you go, so the
   work can be resumed after a container restart.

Start with stage 1 (download and inspect, inventory, the Magpie category distribution). Report what you found before
running the heavy filtering and dedup on the full data.
