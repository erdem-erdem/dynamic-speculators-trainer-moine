"""v2 P4: flag pool rows that overlap the OOD prompts (RedHatAI/speculator_benchmarks @ 2ae86aff + GSM8K test).

Three cheap checks:
  ngram   any shared 13-word shingle with a benchmark prompt (full prompt text, so embedded passages count);
          benchmark prompts shorter than 13 words: exact normalised match
  emb     cosine >= EMB_FLAG to a benchmark prompt (Qwen3-Embedding-0.6B, from P2); 0.80–EMB_FLAG kept as `review`
  kodcode KodCode's own `benchmark_similarity` >= KOD_FLAG

Writes data/processed/v2/bench_hits.parquet (id, domain, sub_domain, method, bench, bench_id, score, flag) and
audit/v2/bench_hits_examples.md. Rows are flagged, not deleted; v2 exports exclude flag == True.

Usage: CUDA_VISIBLE_DEVICES=0 ./run.sh scripts/v2/p4_bench.py
"""
from __future__ import annotations

import json
import os
import re
import sys
import time
from multiprocessing import Pool
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

from bench import load_bench  # noqa: E402
from common import load_config, p, write_json  # noqa: E402

CFG = load_config()
PROC = p(CFG["paths"]["processed"])
V2 = PROC / "v2"
AUD = p(CFG["paths"]["audit"]) / "v2"
N = 13
MIN_ALPHA = 8
EMB_FLAG, EMB_REVIEW = 0.90, 0.80
KOD_FLAG = 0.90
RE_W = re.compile(r"[a-z0-9]+")

BENCH = None
SHINGLES = None
SHORT = None


def words(t):
    return RE_W.findall(str(t).lower())


def informative(win):
    """A shingle counts only if it has >= MIN_ALPHA word tokens (number runs like '13 14 15 ...' match anything)."""
    return sum(not w.isdigit() for w in win) >= MIN_ALPHA


def shingles(ws):
    return {hash(" ".join(ws[i:i + N])) for i in range(len(ws) - N + 1) if informative(ws[i:i + N])}


def init():
    global BENCH, SHINGLES, SHORT
    BENCH = load_bench()
    SHINGLES, SHORT = {}, {}
    for i, t in enumerate(BENCH.text):
        ws = words(t)
        if len(ws) >= N:
            for h in shingles(ws):
                SHINGLES.setdefault(h, i)
        elif ws:
            SHORT.setdefault(" ".join(ws), i)


def scan(path: str):
    d = pd.read_parquet(path, columns=["id", "domain", "sub_domain", "prompt_text"])
    hits = []
    for rid, dom, sub, t in d.itertuples(index=False):
        ws = words(t)
        j = SHORT.get(" ".join(ws))
        if j is None:
            for i in range(len(ws) - N + 1):
                if not informative(ws[i:i + N]):
                    continue
                j = SHINGLES.get(hash(" ".join(ws[i:i + N])))
                if j is not None:
                    break
        if j is not None:
            hits.append((rid, dom, sub, "ngram", BENCH.bench.iat[j], BENCH.bench_id.iat[j], 1.0, True))
    return hits


def main():
    t0 = time.time()
    init()
    files = sorted(str(f) for f in (PROC / "pool").glob("*/*.parquet"))
    os.environ["PYTHONHASHSEED"] = "0"
    with Pool(32, initializer=init) as pool:  # each worker builds the same shingle table (hash is per-process)
        res = pool.map(scan, files, chunksize=1)
    rows = [h for r in res for h in r]
    print(f"ngram: {len(rows):,} hits in {time.time() - t0:.0f}s", flush=True)

    # embeddings
    assert os.environ.get("CUDA_VISIBLE_DEVICES") == "0"
    be = torch.from_numpy(np.load(V2 / "emb" / "_extra" / "bench.npy")).cuda()
    bi = pd.read_parquet(V2 / "emb" / "_extra" / "bench.ids.parquet")
    for f in sorted((V2 / "emb").glob("*/*.npy")):
        if f.parent.name == "_extra":
            continue
        ids = pd.read_parquet(f.with_suffix(".ids.parquet")).id.values
        x = torch.from_numpy(np.load(f)).cuda()
        v, j = (x @ be.T).max(1)
        v, j = v.float().cpu().numpy(), j.cpu().numpy()
        for k in np.nonzero(v >= EMB_REVIEW)[0]:
            rows.append((ids[k], f.parent.name, f.stem, "emb", bi.bench.iat[j[k]], bi.bench_id.iat[j[k]],
                         float(v[k]), bool(v[k] >= EMB_FLAG)))
    print(f"+emb: {len(rows):,} rows in {time.time() - t0:.0f}s", flush=True)

    # kodcode's own label
    k = pd.read_parquet(PROC / "pool" / "coding" / "kodcode.parquet", columns=["id", "meta"])
    k["bs"] = k.meta.map(lambda m: json.loads(m).get("benchmark_similarity"))
    print("kodcode benchmark_similarity quantiles:",
          k.bs.astype(float).quantile([0.5, 0.9, 0.99, 0.999]).round(3).to_dict())
    for rid, bs in k.loc[k.bs.astype(float) >= KOD_FLAG, ["id", "bs"]].itertuples(index=False):
        rows.append((rid, "coding", "kodcode", "kodcode", "kodcode_label", "", float(bs), True))

    h = pd.DataFrame(rows, columns=["id", "domain", "sub_domain", "method", "bench", "bench_id", "score", "flag"])
    V2.mkdir(parents=True, exist_ok=True)
    h.to_parquet(V2 / "bench_hits.parquet", index=False)
    flagged = h[h.flag].drop_duplicates("id")
    summ = {
        "flagged_rows": int(len(flagged)),
        "by_method": h[h.flag].groupby("method").id.nunique().to_dict(),
        "by_bench": h[h.flag].groupby("bench").id.nunique().to_dict(),
        "by_sub_domain": flagged.groupby(flagged.domain + "/" + flagged.sub_domain).size().to_dict(),
        "review_only_rows": int(h[~h.flag].id.nunique()),
        "thresholds": {"ngram": N, "ngram_min_alpha": MIN_ALPHA, "emb_flag": EMB_FLAG, "emb_review": EMB_REVIEW, "kodcode": KOD_FLAG},
    }
    write_json(V2 / "p4_stats.json", summ)
    print(json.dumps(summ, indent=1))
    # examples
    pool_text = {}
    ex = pd.concat([h[h.flag].groupby("method").head(15), h[~h.flag].sort_values("score", ascending=False).head(15)])
    for (dom, sub), g in ex.groupby(["domain", "sub_domain"]):
        t = pd.read_parquet(PROC / "pool" / dom / f"{sub}.parquet", columns=["id", "_dedup_text"])
        pool_text.update(t[t.id.isin(g.id)].set_index("id")._dedup_text.to_dict())
    B = load_bench().set_index(["bench", "bench_id"]).text
    L = ["# OOD overlap examples (v2 P4)", ""]
    for r in ex.itertuples():
        bt = B.get((r.bench, r.bench_id), "") if r.method != "kodcode" else "(KodCode label)"
        L += [f"**{r.method}** · {r.bench} {r.bench_id} · score {r.score:.3f} · flag {r.flag} · {r.domain}/{r.sub_domain}", "",
              "> pool: " + " ".join(str(pool_text.get(r.id, ""))[:400].split()), ">",
              "> bench: " + " ".join(str(bt)[:400].split()), ""]
    AUD.mkdir(parents=True, exist_ok=True)
    (AUD / "bench_hits_examples.md").write_text("\n".join(L))
    print(f"done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
