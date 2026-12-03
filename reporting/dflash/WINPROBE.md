# WINPROBE: what do windows of long thinking answers hold? (2026-12-03)

- **Status:** all planned stages done (target, UltraBERT 150M / 380M × 2 input modes, TopK SAE 2× / 4×, bonus MLP 2×,
  analysis M1–M7, paired contrasts). One post-hoc check (PCA-whitened retrieval) is added and labelled as such; it
  changes the reading of the SAE and MLP results.
- **Requested by the user (2026-12-03):** atomic checks of how windows of 512, 1,024 and 2,048 tokens differ when
  taken from the end of the answer, the end of the thinking and random places of Qwen3-8B thinking answers on
  Nemotron prompts. Compared in (a) the target's hidden states, (b) `dmis-lab/UltraBERT-150M` and `-380M`, (c) a
  learned up-projection of the hidden states at 2× and 4× (TopK SAE). Bonus, added during the run: a plain MLP
  up-projection at 2×, as a simple alternative that cannot collapse. Data: 800 rows reused from the Nemotron thinking
  pilot. GPUs 4–7, plus GPU 3 for the MLP training.
- **Not in scope:** whether the information in a window is what the drafter needs. The gradient side ("need") and
  any generator training are not run here.
- **Page:** https://claude.ai/artifact/GDyMVtr32cteNiGWWyqEWd (source `reporting/dflash/pages/winprobe/`, data from `scripts/dflash_port/winprobe/build_page.py`).
- **Working record:** `dflash_port/winprobe/` (PLAN with dated amendments, TODO, PROGRESS).
- **Code:** `scripts/dflash_port/winprobe/`; unit tests `tests/unit/scripts/test_winprobe.py` (20 pass).
- **Numbers:** `output/dflash-lora/winprobe/results/`:
  - `metrics.csv`, `retrieval.csv`, `lengths.csv`, `cka.csv`, `compare.csv` (paired contrasts), `whiten.csv`
    (post-hoc), `checks.json`, `tables.md`.
  - Intervals are 95 %: basic bootstrap over rows for η² (200 resamples, stratified by domain); Wilson for retrieval
    top-1; paired bootstrap over rows for contrasts (2,000 resamples, stratified). For CKA, an 80 % subsample range.

## Setup

- **Rows:**
  - 800 probe rows, 200 per domain (math, code, stem, chat), sampled with seed 20261203 from the 2,400-row Nemotron
    thinking pilot after removing 7 duplicated prompts.
  - Generation: T 0.6, top-p 0.95, top-k 20, 32K cap.
  - Median answer length: math 10,918, code 10,843, stem 2,459, chat 1,436.
- **Windows** (answer tokens; nested lengths at each place):
  - `end`: the last k tokens. 789 of 800 answers end with `<|im_end|>`, and the last ≈ 500–900 tokens are the reply
    after `</think>`.
  - `think`: the k tokens ending at `</think>` (790 rows).
  - `rand1`, `rand2`: two independent random ends per row.
  - Short answers: windows are cut at the answer start (end and random at 2,048: 30 % cut).
- **Representations:**
  - **`T`:** target layer outputs 2 / 10 / 18 / 26 / 34 / 36, pooled by mean or last token. `T-aux` = layers 2–34
    concatenated (20,480 dims), the generator's current input type.
  - **`U{150,380}`:** UltraBERT mean over the window's tokens, layers 12 / 18 / 24.
    - `-win`: the window's text alone.
    - `-ctx`: the whole prompt + answer text (≤ 32,768 encoder tokens), pooled over the window's span.
  - **`S{18,34}-{2,4}x`:** TopK SAE (k = 64) codes, trained on 25M tokens of the 1,593 other pilot rows, mean over
    the window.
  - **`M{18,34}-2x`:** dense GELU MLP up-projection (8,192), trained by reconstruction on the same tokens.
  - **`-rand`:** the same architecture untrained (control).
- **Metrics:** computed on per-dimension standardized features.

  | Metric | What it shows |
  |---|---|
  | η² | domain share of variance |
  | domain accuracy | 5-fold nearest-centroid |
  | PR | participation ratio within domain |
  | cos same-domain | how alike windows of different rows of one domain are |
  | **retrieval** | a window finds its own trace's other window among the ≈ 200 rows of its domain: top-1, chance 0.5–1.7 % pooled |
  | CKA | similarity of two representations' structure |

## TL;DR (measurements; no final conclusions)

- **A window identifies its own trace, in every representation that averages over the window.**
  - Adjacent windows (end vs the window before it): top-1 0.84 / 0.87 / 0.94 at 512 / 1,024 / 2,048 for `T-aux`
    mean.
  - Windows at two random places of the same trace: 0.57 / 0.63 / 0.71.
  - Chance is about 1 %. Longer windows identify better.
  - Random-place pairs are mostly math and code (291 of 323 pairs at 1,024). Stem and chat answers are too short for
    two separate windows.
- **The last-token state does not.**
  - `T-aux-last` retrieval: 0.04–0.08 everywhere.
  - At `end` and `think` the last token is a fixed token (`<|im_end|>`, `</think>`): windows of different domains
    have cosine 0.55–0.69.
  - Today's generator conditions on a last-token state of the prompt.
- **Domains are easy to tell apart but explain little of the variance.**
  - Domain accuracy 0.90–0.97 for target, UltraBERT and SAE means.
  - η² only 0.08–0.28: most variation is within a domain.
  - End windows (the final reply) are the most domain-alike: same-domain cosine 0.30–0.36 against 0.09–0.24 at
    random places.
- **UltraBERT and the target see similar structure.**
  - CKA between `T-aux` mean and UltraBERT layer 24: 0.86–0.91.
  - 150M ≈ 380M: CKA 0.94–0.99. Retrieval differences are within 3 points, and 380M is never clearly better.
  - The full-answer input beats the window text for 150M in all 9 settings (+2 to +5 points). For 380M it is ahead
    in 2 of 9.
  - Against `T-aux` mean, UltraBERT-150M full-answer is better at random places (+4.5 / +4.8 / +6.6 points, all CIs
    above 0) and worse on adjacent end pairs (−3 / −4 / −2).
  - UltraBERT layers 12 and 18 are clearly weaker than layer 24.
- **The trained SAE (up-projection) identifies traces better at random places than its input layer in the raw
  geometry; after whitening that lead is gone.**
  - Raw:
    - S34-4× vs `T-L34` mean: +7 / +12 / +15 points at 512 / 1,024 / 2,048.
    - S34-4× vs `T-aux` mean: +7 / +9 / +8.
    - S34-4× vs its random-init control: +1 / +5 / +6.
    - Adjacent pairs gain little or lose (vs random init at 512: −6).
    - 4× vs 2×: +1 to +2 points at layer 18; mostly not resolved at layer 34.
  - The SAE spreads variance over more directions: PR 166–235, against 78–103 for the target.
  - Post-hoc whitening of every representation: the target layer rises to the SAE or above (random 1,024: `T-L34`
    0.78 vs S34-4× 0.72). So the raw lead looks like a geometry effect, not shown to be extra information.
- **Bonus MLP: almost lossless per token; its pooled features look collapsed in the raw geometry but are not.**
  - Held-out FVU is 0.011 / 0.018, and it recovers 99.9 % of the next-token loss.
  - Raw: window means have PR 4–8; one component holds 51 % / 60 % of the variance. Domain accuracy drops to
    0.68–0.75. Retrieval falls below its input layer: L34 −10 to −20 points; L18 −1 to −5, one setting +3.
  - Post-hoc whitened: retrieval comes back to about its input layer (L34 random 1,024: 0.75 vs 0.78; 2,048: 0.81 vs
    0.81).
- **Whitening (post hoc) raises most representations at random places**, by 8–17 points for target means and
  UltraBERT. UltraBERT-150M full answer is then the highest: 0.85 / 0.91 at 1,024 / 2,048, against 0.74 / 0.79 for
  `T-aux` mean.

## Retrieval: does a window find its own trace? (top-1; pooled chance 0.5–1.7 %)

| Representation | end 512 | end 1,024 | end 2,048 | think 1,024 | random 512 | random 1,024 | random 2,048 |
|---|---|---|---|---|---|---|---|
| T-aux mean | 0.84 | 0.87 | 0.94 | 0.89 | 0.57 | 0.63 | 0.71 |
| T-aux last | 0.04 | 0.04 | 0.04 | 0.07 | 0.05 | 0.05 | 0.06 |
| T-L18 mean | 0.77 | 0.83 | 0.92 | 0.84 | 0.47 | 0.57 | 0.69 |
| T-L34 mean | 0.84 | 0.86 | 0.93 | 0.91 | 0.57 | 0.61 | 0.65 |
| U150 window text | 0.78 | 0.81 | 0.90 | 0.85 | 0.57 | 0.63 | 0.73 |
| U150 full answer | 0.81 | 0.83 | 0.92 | 0.89 | 0.61 | 0.68 | 0.78 |
| U380 window text | 0.79 | 0.82 | 0.90 | 0.87 | 0.57 | 0.64 | 0.74 |
| U380 full answer | 0.81 | 0.83 | 0.91 | 0.88 | 0.58 | 0.66 | 0.76 |
| SAE L18 2× | 0.74 | 0.83 | 0.93 | 0.85 | 0.58 | 0.66 | 0.75 |
| SAE L18 4× | 0.77 | 0.85 | 0.94 | 0.86 | 0.59 | 0.68 | 0.77 |
| SAE L34 2× | 0.81 | 0.87 | 0.95 | 0.89 | 0.63 | 0.71 | 0.78 |
| SAE L34 4× | 0.81 | 0.88 | 0.95 | 0.90 | 0.64 | 0.72 | 0.80 |
| SAE L18 4× random init | 0.81 | 0.85 | 0.95 | 0.89 | 0.55 | 0.63 | 0.76 |
| SAE L34 4× random init | 0.87 | 0.86 | 0.95 | 0.94 | 0.62 | 0.68 | 0.73 |
| MLP L18 2× | 0.73 | 0.78 | 0.89 | 0.83 | 0.50 | 0.56 | 0.64 |
| MLP L34 2× | 0.66 | 0.65 | 0.79 | 0.76 | 0.44 | 0.51 | 0.54 |
| MLP L18 2× random init | 0.76 | 0.83 | 0.91 | 0.85 | 0.47 | 0.56 | 0.69 |
| MLP L34 2× random init | 0.83 | 0.85 | 0.92 | 0.91 | 0.56 | 0.60 | 0.64 |

- **Pairs (n):** end 734 / 559 / 433; think 485 at 1,024; random 391 / 323 / 235. Wilson half-widths: about ±3 points
  (end) and ±5 points (random).
- **Per domain, random places at 1,024** (math / code / stem / chat; n 160 / 131 / 27 / 5):
  - `T-aux` mean: 0.58 / 0.62 / 0.93 / 1.00.
  - SAE L34 4×: 0.69 / 0.70 / 0.98 / 1.00.
  - Math is the hardest domain to tell traces apart in. Stem and chat have few pairs and high chance.
- **Target layers at random 1,024:** L2 0.66, L10 0.65, L18 0.57, L26 0.61, L34 0.61, L36 0.59. The earliest layer is
  the best, which suggests trace identity is largely lexical (the trace's own vocabulary). This is an interpretation,
  not tested.

## Domains and spread (k = 1,024)

| Representation | η² end | η² think | η² random | domain acc (random) | PR within (random) | cos same-domain end | cos same-domain random |
|---|---|---|---|---|---|---|---|
| T-aux mean | 0.20 | 0.18 | 0.14 | 0.96 | 103 | 0.30 | 0.16 |
| T-aux last | 0.35 | 0.53 | 0.08 | 0.65 | 74 | 0.75 | 0.15 |
| T-L18 mean | 0.21 | 0.17 | 0.13 | 0.94 | 102 | 0.32 | 0.14 |
| T-L34 mean | 0.22 | 0.19 | 0.15 | 0.97 | 78 | 0.32 | 0.17 |
| U150 window text | 0.27 | 0.24 | 0.20 | 0.91 | 58 | 0.34 | 0.22 |
| U150 full answer | 0.28 | 0.27 | 0.21 | 0.92 | 55 | 0.34 | 0.24 |
| U380 window text | 0.27 | 0.26 | 0.21 | 0.90 | 58 | 0.35 | 0.23 |
| U380 full answer | 0.28 | 0.27 | 0.21 | 0.91 | 54 | 0.36 | 0.24 |
| SAE L18 2× | 0.17 | 0.14 | 0.11 | 0.92 | 170 | 0.20 | 0.13 |
| SAE L18 4× | 0.13 | 0.11 | 0.08 | 0.93 | 235 | 0.16 | 0.09 |
| SAE L34 2× | 0.18 | 0.14 | 0.11 | 0.94 | 166 | 0.21 | 0.12 |
| SAE L34 4× | 0.14 | 0.11 | 0.08 | 0.94 | 234 | 0.17 | 0.09 |
| SAE L18 4× random init | 0.12 | 0.09 | 0.07 | 0.95 | 284 | 0.17 | 0.07 |
| SAE L34 4× random init | 0.12 | 0.10 | 0.08 | 0.97 | 236 | 0.17 | 0.08 |
| MLP L18 2× | 0.32 | 0.29 | 0.31 | 0.75 | 8 | 0.30 | 0.26 |
| MLP L34 2× | 0.36 | 0.31 | 0.38 | 0.68 | 4 | 0.39 | 0.36 |
| MLP L18 2× random init | 0.22 | 0.19 | 0.16 | 0.94 | 84 | 0.33 | 0.17 |
| MLP L34 2× random init | 0.22 | 0.19 | 0.16 | 0.96 | 55 | 0.32 | 0.18 |

η² CIs are about ±0.01–0.02 (`metrics.csv`). The full M1–M4 grid at 512 / 1,024 / 2,048 is in `tables.md`.

## Window length (M6, mean pooling)

- Same-row cosine between nested windows, after domain centering:
  - 512 vs 1,024: 0.86–0.95;
  - 1,024 vs 2,048: 0.87–0.96;
  - different rows: about 0.
- A 512-token window already points the same way as the 2,048 window that contains it; the longer window sharpens it.
  The end place has the lowest values (0.84–0.92), consistent with the reply after `</think>` differing from the
  reasoning before it.

## Representations compared (M7, debiased linear CKA, random 1,024; 80 % subsample ranges ±0.01–0.02)

- **Target internal:** `T-aux` mean vs L18 0.95, vs L34 0.90; mean vs last 0.46.
- **UltraBERT vs target:** `T-aux` mean vs U150 / U380 at layer 24: 0.86–0.88.
- **UltraBERT internal:** 150M vs 380M 0.94–0.96; window text vs full answer 0.95–0.98.
- **SAE:**
  - Each random-init SAE stays close to its input layer (0.95–0.97).
  - The trained SAEs move away from it (0.78–0.86) and towards UltraBERT (S34 vs U: 0.87–0.89).
- **MLP:** the trained MLP is far from everything (0.41–0.55), including its own input layer (0.47) and its random init
  (0.65–0.67).

## SAE and MLP quality (held out: 100 probe rows, 840K tokens; CE on 20 rows; clean CE 0.258)

| Model | FVU | CE recovered vs mean ablation | Gate (FVU < 0.35, recovered ≥ 0.5) |
|---|---|---|---|
| SAE L18 2× / 4× | 0.376 / 0.353 | 0.936 / 0.949 | **fail** (FVU) |
| SAE L34 2× / 4× | 0.259 / 0.235 | 0.944 / 0.961 | pass |
| MLP L18 2× / L34 2× | 0.011 / 0.018 | 0.9996 / 0.9992 | pass |
| random-init controls | 0.88–1.04 | −0.04 to 0.43 | fail |

## Post-hoc: whitened retrieval (decided after seeing the MLP result)

- **Why:** the pre-registered metrics use cosine geometry on per-dimension standardized features. The MLP's pooled
  features looked collapsed (PR 4–8). The check asks whether the trace information is gone, or only drowned by a few
  dominant directions.
- **Method** (`whiten_check.py`, `results/whiten.csv`):
  - Each representation is PCA-whitened: fit on all of its windows (unsupervised; the rows used for retrieval are
    included), top 256 components scaled to unit variance.
  - Retrieval is then redone on the same pairs.
  - Run at 1,024 and 2,048 only.
- **Variance in the top 1 / top 10 components (before whitening):**

  | Representation | Top 1 | Top 10 |
  |---|---|---|
  | target means | 0.07–0.09 | 0.32–0.38 |
  | UltraBERT | 0.14–0.17 | 0.44–0.47 |
  | SAE | 0.03–0.07 | 0.15–0.24 |
  | MLP L18 / L34 trained | **0.51 / 0.60** | 0.60 / 0.77 |
  | MLP random init | 0.10–0.11 | 0.36–0.40 |

- **Retrieval top-1, raw → whitened** (Wilson ±5 points at random 1,024, ±6 at random 2,048):

  | Representation | end 1,024 | think 1,024 | random 1,024 | random 2,048 |
  |---|---|---|---|---|
  | T-aux mean | 0.87 → 0.89 | 0.89 → 0.91 | 0.63 → 0.74 | 0.71 → 0.79 |
  | T-aux last | 0.04 → 0.03 | 0.07 → 0.02 | 0.05 → 0.05 | 0.06 → 0.05 |
  | T-L18 mean | 0.83 → 0.89 | 0.84 → 0.89 | 0.57 → 0.70 | 0.69 → 0.79 |
  | T-L34 mean | 0.86 → 0.91 | 0.91 → 0.94 | 0.61 → 0.78 | 0.65 → 0.81 |
  | U150 window text | 0.81 → 0.92 | 0.85 → 0.96 | 0.63 → 0.79 | 0.73 → 0.86 |
  | U150 full answer | 0.83 → 0.95 | 0.89 → 0.97 | 0.68 → **0.85** | 0.78 → **0.91** |
  | U380 window text | 0.82 → 0.93 | 0.87 → 0.96 | 0.64 → 0.80 | 0.74 → 0.89 |
  | U380 full answer | 0.83 → 0.94 | 0.88 → 0.97 | 0.66 → 0.83 | 0.76 → 0.90 |
  | SAE L18 4× | 0.85 → 0.84 | 0.86 → 0.86 | 0.68 → 0.70 | 0.77 → 0.78 |
  | SAE L34 4× | 0.88 → 0.87 | 0.90 → 0.91 | 0.72 → 0.72 | 0.80 → 0.80 |
  | SAE L34 2× | 0.87 → 0.90 | 0.89 → 0.92 | 0.71 → 0.77 | 0.78 → 0.82 |
  | SAE L34 4× random init | 0.86 → 0.82 | 0.94 → 0.91 | 0.68 → 0.69 | 0.73 → 0.73 |
  | MLP L18 2× | 0.78 → 0.89 | 0.83 → 0.89 | 0.56 → 0.71 | 0.64 → 0.79 |
  | MLP L34 2× | 0.65 → 0.89 | 0.76 → 0.93 | 0.51 → 0.75 | 0.54 → 0.81 |
  | MLP L34 2× random init | 0.85 → 0.91 | 0.91 → 0.94 | 0.60 → 0.77 | 0.64 → 0.82 |

  All 20 representations are in `whiten.csv`. The whitened PR is 200–233 for all of them; with 256 unit-variance
  components it carries no information and is not used.
- **Measured:**
  - The trained MLP recovers to about its input layer: L34 0.75 vs `T-L34` 0.78 at random 1,024, and 0.81 vs 0.81 at
    2,048. In the raw geometry, one or a few directions dominate its window means.
  - Whitening raises the target means and UltraBERT by 8–17 points at random places. UltraBERT-150M full answer is
    the highest (0.85 / 0.91).
  - Whitening leaves the SAEs about where they were, and the SAE's raw lead over its input layer disappears: S34-4×
    0.72 vs `T-L34` 0.78 at random 1,024, both whitened. No paired contrast was run on the whitened features, so these
    differences carry the Wilson widths above (±5 points), and some overlap.
- **Interpretation (not tested further):** the raw-geometry gains of the SAE over the target look like a geometry
  effect: the SAE spreads variance evenly, much as whitening does. They are not shown to be extra trace information.
  The same check says the MLP keeps the trace information but stores it unevenly across directions.

## Limitations

- **Data:** one dataset (Nemotron pilot), 800 rows, one generation per prompt.
  - Random-place pairs are 90 % math and code.
  - Chat and stem enter retrieval mostly through end and think pairs.
- **Geometry:** the metrics measure cosine geometry on standardized features, not what a trained readout could
  extract. The post-hoc whitening check shows how much this matters: retrieval moves by up to 24 points, and
  the ranking changes (SAE vs target). The whitening was fit on the same windows it was tested on (unsupervised).
- **SAE and MLP:**
  - One seed each.
  - The L18 SAEs miss the pre-registered FVU bar by 0.003–0.026.
  - The MLP uses lr 10⁻³ against the SAE's 2·10⁻⁴ (PLAN amendment).
- **Adjacent pairs:** `end` vs `end-prev` windows touch, so local continuity helps retrieval. Random pairs are the
  cleaner test of trace-level identity.
- **Information vs use:** nothing here says whether trace identity is what the drafter needs at that point. That needs
  the gradient side (does the adapter need differ per trace and align with these features), which was not run.

## Open questions

- Is the row-specific information that windows carry also row-specific *need* for the drafter (the GENDIAG gradient
  budget, at window cut points)?
- Is trace identity mostly lexical? Layer 2 is best among target layers; an n-gram overlap baseline would test this.
- Does a readout trained for trace identity (instead of fixed cosine geometry) order the representations the same way
  as whitened retrieval? Paired contrasts on whitened features were not run.
- Why do the trained SAEs gain at random places but not on adjacent windows in the raw geometry, while the random SAEs
  keep local similarity?
