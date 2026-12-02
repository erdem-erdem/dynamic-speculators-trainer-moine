"""AMB rank sweep: add the analysis records to each rank's private HF repo (after the analysis queue is done).
GENDIAG diag.jsonl (probes + trajectory windows; snapshots stay local), reading controls, posthoc dynamics and the
best-validation test / OOD records when they exist. Token from HF_TOKEN in the env only.

    HF_TOKEN=... .venv/bin/python scripts/dflash_port/amb_rank/push_analysis.py [RANK ...]
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

from huggingface_hub import HfApi

ROOT = Path(__file__).resolve().parents[3]
RUNS = Path("/workspace/yusuf/runs/amb_rank")
OUT = ROOT / "output/dflash-lora/amb_rank"


def files(r: int) -> dict[str, Path]:
    name = f"newmix100k-amb-attn-r{r}-3ep-kl-pt256"
    f = {"analysis/gendiag/diag.jsonl": RUNS / f"gendiag/r{r}/diag.jsonl",
         "analysis/controls.json": OUT / f"controls/controls_r{r}.json",
         "analysis/posthoc_dynamics.json": OUT / f"posthoc/posthoc_r{r}.json"}
    for p in RUNS.glob(f"bestval/u*/newmix100k/{name}/offline_eval/**/*.json"):
        f[f"analysis/bestval/{p.parts[len(RUNS.parts) + 1]}/{p.name}"] = p
    for p in RUNS.glob(f"bestval/u*/newmix100k/{name}/run_record_*.json"):
        f[f"analysis/bestval/{p.parts[len(RUNS.parts) + 1]}/{p.name}"] = p
    return f


def main():
    api = HfApi(token=os.environ["HF_TOKEN"])
    ranks = [int(x) for x in sys.argv[1:]] or [4, 8, 16, 32, 128, 256, 512, 1024]
    for r in ranks:
        repo = f"erdem-erdem/dyn-spec-dflash-newmix100k-amb-attn-r{r}-3ep-kl-pt256"
        for dst, src in files(r).items():
            if not src.is_file():
                print(f"r{r}: missing {src}")
                continue
            api.upload_file(path_or_fileobj=str(src), path_in_repo=dst, repo_id=repo, repo_type="model",
                            commit_message=f"amb_rank analysis: {dst}")
            print(f"r{r}: {dst} <- {src}", flush=True)


if __name__ == "__main__":
    main()
