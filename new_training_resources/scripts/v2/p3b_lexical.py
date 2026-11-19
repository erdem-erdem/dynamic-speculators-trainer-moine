"""v2 P3b: word overlap of embedding-close pairs + Lean canonical forms (CPU).

Embeddings rate different problems in narrow domains (Python, Lean, TikZ) as near-identical, so a pair is a true
copy only if it is close in meaning AND in wording. For every kNN pair inside one domain with cosine >= 0.93,
this computes the Jaccard of word 3-grams of `_dedup_text`.
Lean: statements share boilerplate, so copies are found by a canonical form instead (binder / hypothesis names
renamed in order of appearance, whitespace normalised): equal canonical form = same theorem.

Writes data/processed/v2/knn/edges_093.npy (2 x E int64, global row ids, a < b),
       data/processed/v2/knn/edges_093_sim_jacc.npy (2 x E float32: cosine, jaccard),
       data/processed/v2/lean_canonical.parquet (id, canon).

Usage: ./run.sh scripts/v2/p3b_lexical.py
"""
from __future__ import annotations

import re
import sys
import time
from multiprocessing import Pool
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from common import load_config, p  # noqa: E402

CFG = load_config()
PROC = p(CFG["paths"]["processed"])
KNN = PROC / "v2" / "knn"
W = re.compile(r"[a-z]+|\d+|[^\sa-z\d]")
SOFT = 0.93
TXT = A = B = None


def sh(t):
    w = W.findall(str(t).lower())
    return set(zip(w, w[1:], w[2:]))


def job(rng):
    lo, hi = rng
    out = np.zeros(hi - lo, dtype=np.float32)
    cache = {}
    for k in range(lo, hi):
        x, y = A[k], B[k]
        sx = cache.get(x)
        if sx is None:
            sx = cache[x] = sh(TXT[x])
        sy = cache.get(y)
        if sy is None:
            sy = cache[y] = sh(TXT[y])
        out[k - lo] = len(sx & sy) / max(1, len(sx | sy))
    return out


RE_BINDER = re.compile(r"[\(\{\[]\s*([^\s():{}\[\]][^():{}\[\]]*?)\s*:")


def lean_canon(t: str) -> str:
    t = " ".join(str(t).split())
    names = []
    for m in RE_BINDER.finditer(t):
        for nm in m.group(1).split():
            if nm not in names and re.fullmatch(r"[^\s\d][^\s]*", nm):
                names.append(nm)
    for i, nm in enumerate(sorted(names, key=len, reverse=True)):
        t = re.sub(rf"(?<![\w.']){re.escape(nm)}(?![\w'])", f"⟨{names.index(nm)}⟩", t)
    return t


def main():
    global TXT, A, B
    t0 = time.time()
    idx = pd.read_parquet(KNN / "index.parquet")
    I = np.load(KNN / "idx.npy")
    S = np.load(KNN / "sim.npy").astype(np.float32)
    TXT = np.concatenate([pd.read_parquet(PROC / "pool" / d / f"{s}.parquet", columns=["_dedup_text"])._dedup_text.values
                          for d, s in idx[["domain", "sub_domain"]].drop_duplicates().itertuples(index=False)])
    assert len(TXT) == len(idx)
    dom = idx.domain.to_numpy(dtype=object)
    r, c = np.nonzero(S >= SOFT)
    a, b, s = r, I[r, c], S[r, c]
    m = dom[a] == dom[b]
    a, b, s = a[m], b[m], s[m]
    lo_, hi_ = np.minimum(a, b), np.maximum(a, b)
    e = pd.DataFrame({"a": lo_, "b": hi_, "s": s}).groupby(["a", "b"], as_index=False).s.max()
    A, B = e.a.to_numpy(), e.b.to_numpy()
    print(f"edges (cos >= {SOFT}, same domain): {len(e):,}", flush=True)
    chunks = [(i, min(i + 50000, len(A))) for i in range(0, len(A), 50000)]
    with Pool(64) as pool:
        J = np.concatenate(pool.map(job, chunks))
    np.save(KNN / "edges_093.npy", np.stack([A, B]).astype(np.int64))
    np.save(KNN / "edges_093_sim_jacc.npy", np.stack([e.s.to_numpy(), J]).astype(np.float32))
    lean = pd.read_parquet(PROC / "pool" / "formal_structured" / "lean.parquet", columns=["id", "_dedup_text"])
    lean["canon"] = lean._dedup_text.map(lean_canon)
    lean[["id", "canon"]].to_parquet(PROC / "v2" / "lean_canonical.parquet", index=False)
    dup = lean.canon.duplicated().sum()
    print(f"lean canonical forms: {lean.canon.nunique():,} of {len(lean):,} ({dup:,} copies) ; {time.time() - t0:.0f}s")
    for t in lean._dedup_text.head(2):
        print("   ", t[:160], "\n -> ", lean_canon(t)[:160])


if __name__ == "__main__":
    main()
