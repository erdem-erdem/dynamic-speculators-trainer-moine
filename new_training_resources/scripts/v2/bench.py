"""OOD prompts the training data must not overlap (v2 P4): RedHatAI/speculator_benchmarks @ 2ae86aff (the files
`ood_set.py` / `external_validation.py` use) + openai/gsm8k test. Returns a DataFrame: bench, bench_id, text."""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import pandas as pd  # noqa: E402
from huggingface_hub import snapshot_download  # noqa: E402

import common  # noqa: E402, F401  (sets HF cache env)

SPEC_REPO, SPEC_REV = "RedHatAI/speculator_benchmarks", "2ae86affa2cb97a972b7fc681dd51c04fbff083e"
SPEC_FILES = ["HumanEval", "math_reasoning", "qa", "question", "rag", "summarization", "tool_call", "translation"]


def _text(x) -> str:
    if isinstance(x, list):  # multi-turn (MT-Bench) or message lists
        return "\n".join(_text(t) for t in x)
    if isinstance(x, dict):
        return str(x.get("content") or x.get("value") or "")
    return str(x or "")


def load_bench() -> pd.DataFrame:
    root = Path(snapshot_download(SPEC_REPO, repo_type="dataset", revision=SPEC_REV))
    rows = []
    for name in SPEC_FILES:
        for i, line in enumerate(open(root / f"{name}.jsonl")):
            r = json.loads(line)
            q = r.get("prompt", r.get("turns"))
            bid = f'{r.get("task_id", r.get("question_id", i))}#{i}'  # ids repeat inside tool_call
            rows.append({"bench": name, "bench_id": bid, "text": _text(q)})
    g = Path(snapshot_download("openai/gsm8k", repo_type="dataset"))
    t = pd.read_parquet(g / "main" / "test-00000-of-00001.parquet")
    rows += [{"bench": "gsm8k_test", "bench_id": str(i), "text": q} for i, q in enumerate(t.question)]
    return pd.DataFrame(rows)


if __name__ == "__main__":
    b = load_bench()
    print(b.bench.value_counts().to_dict())
    print(b.groupby("bench").text.apply(lambda s: s.str.len().median()).to_dict())
