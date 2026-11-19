"""v2 P3: same-meaning neighbours, dup-rate tables, threshold samples, and topic clusters (GPU 0).

Steps (each resumable; outputs under data/processed/v2/):
  knn       exact cosine top-K over the whole pool (all domains) -> knn/{index.parquet, idx.npy, sim.npy}
  report    dup rate per sub-domain at several thresholds (within domain, union-find) + sampled pairs per
            similarity bin -> audit/v2/semdup_rates.csv, audit/v2/semdup_samples/{domain}.md
  clusters  spherical k-means per sub-domain, k = clip(sqrt(n), 20, 600) -> clusters/{domain}/{sub}.parquet

Usage: CUDA_VISIBLE_DEVICES=0 ./run.sh scripts/v2/p3_semantic.py [knn|report|clusters|all] [--force]
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

from common import load_config, p, write_json  # noqa: E402

CFG = load_config()
PROC = p(CFG["paths"]["processed"])
V2 = PROC / "v2"
EMB = V2 / "emb"
KNN = V2 / "knn"
AUD = p(CFG["paths"]["audit"]) / "v2"
K = 16
THRESHOLDS = [0.85, 0.90, 0.93, 0.95, 0.97]
BINS = [(0.85, 0.90), (0.90, 0.93), (0.93, 0.95), (0.95, 0.97), (0.97, 1.01)]


def gpu():
    assert os.environ.get("CUDA_VISIBLE_DEVICES") == "0", "run with CUDA_VISIBLE_DEVICES=0"
    return torch.device("cuda")


def emb_files():
    fs = sorted(f for f in EMB.glob("*/*.npy") if f.parent.name != "_extra")
    return fs


def load_all():
    idx, arrs = [], []
    for f in emb_files():
        ids = pd.read_parquet(f.with_suffix(".ids.parquet"))
        ids["domain"], ids["sub_domain"] = f.parent.name, f.stem
        idx.append(ids)
        arrs.append(np.load(f, mmap_mode="r"))
    index = pd.concat(idx, ignore_index=True)
    return index, arrs


def step_knn(force):
    if (KNN / "sim.npy").exists() and not force:
        print("knn exists, skipped")
        return
    dev = gpu()
    index, arrs = load_all()
    n = len(index)
    keys = torch.empty((n, arrs[0].shape[1]), dtype=torch.float16, device=dev)
    o = 0
    for a in arrs:
        keys[o:o + len(a)] = torch.from_numpy(np.ascontiguousarray(a)).to(dev)
        o += len(a)
    print(f"keys on GPU: {n:,} x {keys.shape[1]}", flush=True)
    I = np.zeros((n, K), dtype=np.int32)
    S = np.zeros((n, K), dtype=np.float16)
    t0, B = time.time(), 4096
    with torch.inference_mode():
        for s in range(0, n, B):
            q = keys[s:s + B]
            sim = q @ keys.T
            sim[torch.arange(len(q), device=dev), torch.arange(s, s + len(q), device=dev)] = -2  # self
            v, i = sim.topk(K, dim=1)
            I[s:s + len(q)] = i.int().cpu().numpy()
            S[s:s + len(q)] = v.cpu().numpy()
            if (s // B) % 50 == 0:
                print(f"  {s:,}/{n:,} {time.time() - t0:.0f}s", flush=True)
    KNN.mkdir(parents=True, exist_ok=True)
    index.to_parquet(KNN / "index.parquet", index=False)
    np.save(KNN / "idx.npy", I)
    np.save(KNN / "sim.npy", S)
    print(f"knn done in {time.time() - t0:.0f}s")


def groups_at(I, S, dom_arr, th, scope="domain"):
    """Connected components over kNN edges with sim >= th; scope 'domain' keeps edges inside one domain.
    Returns a component label per row (labels are arbitrary ints)."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    n = len(I)
    rows, cols = np.nonzero(S >= th)
    a, b = rows, I[rows, cols]
    if scope == "domain":
        m = dom_arr[a] == dom_arr[b]
        a, b = a[m], b[m]
    g = coo_matrix((np.ones(len(a), dtype=np.int8), (a, b)), shape=(n, n))
    return connected_components(g, directed=False)[1]


def step_report(force):
    index = pd.read_parquet(KNN / "index.parquet")
    I, S = np.load(KNN / "idx.npy"), np.load(KNN / "sim.npy").astype(np.float32)
    dom = index.domain.to_numpy(dtype=object)
    key = (index.domain + "/" + index.sub_domain).to_numpy(dtype=object)
    rates = []
    group_cols = {}
    for th in THRESHOLDS:
        t0 = time.time()
        g = groups_at(I, S, dom, th)
        group_cols[th] = g
        df = pd.DataFrame({"key": key, "g": g})
        # a row is "removable" if it is not the first member of its group (keep one per group)
        first = ~pd.Series(g).duplicated().values
        df["removed"] = ~first
        r = df.groupby("key").removed.agg(["size", "sum"])
        for k, row in r.iterrows():
            rates.append({"key": k, "threshold": th, "rows": int(row["size"]), "removed": int(row["sum"]),
                          "removed_pct": round(100 * row["sum"] / row["size"], 2)})
        print(f"threshold {th}: groups done in {time.time() - t0:.0f}s, removable {int(df.removed.sum()):,}", flush=True)
    rt = pd.DataFrame(rates)
    AUD.mkdir(parents=True, exist_ok=True)
    piv = rt.pivot(index="key", columns="threshold", values="removed_pct")
    piv.insert(0, "rows", rt.groupby("key").rows.first())
    piv.to_csv(AUD / "semdup_rates.csv")
    print(piv.to_string())
    # cross-domain top-1 similarity (info)
    other = dom[I] != dom[:, None]
    xs = np.where(other, S, -1).max(1)
    xd = pd.DataFrame({"key": key, "x": xs})
    xr = xd.groupby("key").x.apply(lambda s: pd.Series({">=0.90": (s >= 0.90).mean() * 100,
                                                        ">=0.95": (s >= 0.95).mean() * 100})).unstack().round(2)
    xr.to_csv(AUD / "semdup_cross_domain.csv")
    print("cross-domain share of rows with a neighbour in another domain (%):\n" + xr.to_string())
    # samples per similarity bin (within domain), with texts
    texts = load_texts(index)
    rng = np.random.default_rng(1234)
    sd = AUD / "semdup_samples"
    sd.mkdir(parents=True, exist_ok=True)
    top = S[:, 0]
    nb = I[:, 0]
    same = dom[nb] == dom
    for d in sorted(set(dom)):
        L = [f"# Same-meaning candidate pairs — {d}", "",
             "Top-1 neighbour inside the domain, sampled per cosine bin (Qwen3-Embedding-0.6B, `_dedup_text`).",
             "Decide per domain: the lowest bin where pairs are still 'the same prompt' = the threshold.", ""]
        for lo, hi in BINS:
            cand = np.nonzero((dom == d) & same & (top >= lo) & (top < hi))[0]
            L += [f"## cosine {lo:.2f}–{min(hi, 1):.2f}  ({len(cand):,} rows have their top neighbour here)", ""]
            for x in rng.choice(cand, size=min(12, len(cand)), replace=False):
                y = nb[x]
                L += [f"**{top[x]:.3f}** · {key[x]} ↔ {key[y]}", "",
                      "> " + short(texts[x]), ">", "> " + short(texts[y]), ""]
        (sd / f"{d}.md").write_text("\n".join(L))
    write_json(V2 / "p3_report_done.json", {"thresholds": THRESHOLDS})


def short(t, n=350):
    t = " ".join(str(t).split())
    return t if len(t) <= n else t[:n] + " …"


def load_texts(index):
    out = np.empty(len(index), dtype=object)
    o = 0
    # index rows are in emb file order, which equals pool file order; read texts in the same order
    for f in emb_files():
        pool = PROC / "pool" / f.parent.name / f"{f.stem}.parquet"
        t = pd.read_parquet(pool, columns=["_dedup_text"])._dedup_text.values
        out[o:o + len(t)] = t
        o += len(t)
    assert o == len(index)
    return out


def kmeans(x: torch.Tensor, k: int, iters: int = 25, seed: int = 1234):
    g = torch.Generator(device=x.device).manual_seed(seed)
    c = x[torch.randperm(len(x), generator=g, device=x.device)[:k]].clone()
    for _ in range(iters):
        a = torch.empty(len(x), dtype=torch.long, device=x.device)
        for s in range(0, len(x), 65536):
            a[s:s + 65536] = (x[s:s + 65536] @ c.T).argmax(1)
        c2 = torch.zeros_like(c).index_add_(0, a, x)
        cnt = torch.bincount(a, minlength=k)
        empty = cnt == 0
        c2[empty] = x[torch.randint(len(x), (int(empty.sum()),), generator=g, device=x.device)]
        c = torch.nn.functional.normalize(c2, dim=1)
    sim = torch.empty(len(x), device=x.device)
    for s in range(0, len(x), 65536):
        v, a[s:s + 65536] = (x[s:s + 65536] @ c.T).max(1)
        sim[s:s + 65536] = v
    return a.cpu().numpy(), sim.cpu().numpy()


def step_clusters(force):
    dev = gpu()
    out_dir = V2 / "clusters"
    stats = {}
    for f in emb_files():
        out = out_dir / f.parent.name / f"{f.stem}.parquet"
        if out.exists() and not force:
            continue
        ids = pd.read_parquet(f.with_suffix(".ids.parquet"))
        x = torch.from_numpy(np.load(f)).to(dev).float()
        k = int(np.clip(round(np.sqrt(len(x))), 20, 600))
        k = min(k, len(x))
        a, s = kmeans(x, k)
        ids["cluster_v2"] = a.astype(np.int32)
        ids["centroid_sim"] = s.astype(np.float32)
        out.parent.mkdir(parents=True, exist_ok=True)
        ids.to_parquet(out, index=False)
        vc = ids.cluster_v2.value_counts()
        stats[f"{f.parent.name}/{f.stem}"] = {"rows": len(ids), "k": k, "largest_share_pct": round(100 * vc.iloc[0] / len(ids), 2),
                                              "median_size": int(vc.median()), "smallest": int(vc.iloc[-1])}
        print(f"{f.parent.name}/{f.stem}: k={k} largest {vc.iloc[0]:,} median {int(vc.median())}", flush=True)
    if stats:
        write_json(V2 / "p3_cluster_stats.json", stats)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("step", nargs="?", default="all", choices=["knn", "report", "clusters", "all"])
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    if a.step in ("knn", "all"):
        step_knn(a.force)
    if a.step in ("report", "all"):
        step_report(a.force)
    if a.step in ("clusters", "all"):
        step_clusters(a.force)


if __name__ == "__main__":
    main()
