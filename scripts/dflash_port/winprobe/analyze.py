"""WINPROBE stage 5 (2026-12-03): metrics M1-M7 over every representation, place and window length.

    python analyze.py [--only T,U,S] [--boot 200]

Representations (PLAN.md): T-L{l}-{mean,last} (l in 2,10,18,26,34,36), T-aux-{mean,last} (5 aux layers concatenated),
U{150,380}-{win,ctx}-L{12,18,24} (mean), S{18,34}-{2,4}x[-rand]-{mean,last}, M{18,34}-2x[-rand]-{mean,last}
(dense MLP up-projection, bonus). Each representation is standardized per
dimension over all its windows (all places and lengths), constant dimensions dropped.

Outputs in output/dflash-lora/winprobe/results/: metrics.csv (M1-M4 per rep × place × k), retrieval.csv (M5, with
per-domain top-1), lengths.csv (M6), cka.csv (M7, long form, with 80 % subsample ranges for the main pairs),
checks.json (encoder span coverage, SAE gate), summary.json, tables.md.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

import common as C

RES = C.OUT / "results"
MAIN = ["T-aux-mean", "T-aux-last", "T-L18-mean", "T-L34-mean",
        "U150-win-L24", "U150-ctx-L24", "U380-win-L24", "U380-ctx-L24",
        "S18-2x-mean", "S18-4x-mean", "S34-2x-mean", "S34-4x-mean",
        "S18-2x-rand-mean", "S18-4x-rand-mean", "S34-2x-rand-mean", "S34-4x-rand-mean",
        "M18-2x-mean", "M34-2x-mean", "M18-2x-rand-mean", "M34-2x-rand-mean"]
MAIN_KEYS = [f"{p}/{k}" for k in C.LENGTHS for p in C.PLACES]
CKA_RANGE_KEYS = ["rand1/1024", "end/1024", "think/1024"]


# ----------------------------------------------------------------------------------------------- loading
def probe_ids():
    rows = pd.read_parquet(C.OUT / "rows.parquet")
    p = rows[rows.split == "probe"].sort_values("id").reset_index(drop=True)
    return p.id.to_numpy(), p.category.to_numpy()


def merge_shards(pattern, ids):
    files = sorted((C.OUT / "feats").glob(pattern))
    zs = [np.load(f, allow_pickle=True) for f in files]
    got = np.concatenate([z["ids"] for z in zs])
    order = {v: i for i, v in enumerate(got)}
    idx = np.array([order[i] for i in ids])
    return zs, idx


def load_reps(ids, families):
    """name -> array [n_rows, K, d] (float32, NaN rows where the window does not exist)."""
    keys = C.window_keys()
    reps = {}
    if "T" in families:
        zs, idx = merge_shards("target_shard*.npz", ids)
        assert all(list(z["keys"]) == keys for z in zs)
        x = np.concatenate([z["x"] for z in zs])[idx]  # [n, K, 6, 2, 4096]
        layers = list(zs[0]["layers"])
        for li, l in enumerate(layers):
            for pi, pool in enumerate(("mean", "last")):
                reps[f"T-L{l}-{pool}"] = x[:, :, li, pi]
        for pi, pool in enumerate(("mean", "last")):
            aux = [layers.index(l) for l in C.AUX]
            reps[f"T-aux-{pool}"] = x[:, :, aux, pi].reshape(len(ids), len(keys), -1)
    if "U" in families:
        for m in ("150", "380"):
            for mode in ("win", "ctx"):
                f = C.OUT / "feats" / f"u{m}m-{mode}.npz"
                if not f.exists():
                    print(f"missing {f.name}")
                    continue
                z = np.load(f, allow_pickle=True)
                assert list(z["keys"]) == keys and (z["ids"] == ids).all()
                for li, l in enumerate(z["layers"]):
                    reps[f"U{m}-{mode}-L{l}"] = z["x"][:, :, li]
    for fam, pattern in (("S", "sae_shard*.npz"), ("M", "mlp_shard*.npz")):
        if fam not in families or not list((C.OUT / "feats").glob(pattern)):
            continue
        zs, idx = merge_shards(pattern, ids)
        for name in [n for n in zs[0].files if n.startswith(fam)]:
            x = np.concatenate([z[name] for z in zs])[idx].astype(np.float32)
            for pi, pool in enumerate(("mean", "last")):
                reps[f"{name}-{pool}"] = x[:, :, pi]
    return reps


def family(name):
    return {"T": "target", "U": "ultrabert", "S": "sae", "M": "mlp"}[name[0]]


# ----------------------------------------------------------------------------------------------- per representation
def standardized(x):
    """x [n, K, d] -> list of K arrays [n, d'] standardized over all non-NaN windows of the representation."""
    blocks = [x[:, j].astype(np.float64) for j in range(x.shape[1])]
    mu, sd, keep = C.standardize_fit(blocks)
    return [np.where(np.isnan(b).any(1, keepdims=True), np.nan, C.standardize_apply(np.nan_to_num(b), mu, sd, keep))
            for b in blocks], int(keep.sum())


def analyze_rep(name, x, cats, win_by_key, args):
    keys = C.window_keys()
    Z, d_kept = standardized(x)
    met, ret, lens, grams = [], [], [], {}
    for key in MAIN_KEYS:
        j = keys.index(key)
        m = ~np.isnan(Z[j]).any(1)
        X, y = Z[j][m], cats[m]
        G = X @ X.T
        e = C.eta2_gram(G, y)
        boots = [C.eta2_gram(G, y, b) for b in C.stratified_boot(y, args.boot)]
        same, diff = C.cos_stats(X, y)
        place, k = key.split("/")
        met.append({"rep": name, "family": family(name), "place": place, "k": int(k), "n": int(m.sum()),
                    "dims": d_kept, "eta2": e, "eta2_lo": float(2 * e - np.quantile(boots, .975)),
                    "eta2_hi": float(2 * e - np.quantile(boots, .025)), "nc_acc": C.nearest_centroid_cv(X, y),
                    "cos_same_domain": same, "cos_diff_domain": diff, "pr_within": C.participation_ratio(X, y),
                    "short_share": float(win_by_key[key].short.mean())})
        grams[key] = (m, G)
    for k in C.LENGTHS:
        for a, b in C.PAIRS:
            ja, jb = keys.index(f"{a}/{k}"), keys.index(f"{b}/{k}")
            wa, wb = win_by_key[f"{a}/{k}"], win_by_key[f"{b}/{k}"]
            valid = np.array([C.pair_valid(wa.loc[i] if i in wa.index else None, wb.loc[i] if i in wb.index else None)
                              for i in win_by_key["ids"]])
            r = C.retrieval(Z[ja][valid], Z[jb][valid], cats[valid])
            per = {c: C.retrieval(Z[ja][valid & (cats == c)], Z[jb][valid & (cats == c)], cats[valid & (cats == c)])
                   for c in C.CATS}
            ret.append({"rep": name, "family": family(name), "pair": f"{a}~{b}", "k": k, **{x: r[x] for x in
                        ("n", "top1", "mrr", "chance")}, "top1_lo": r["top1_ci"][0], "top1_hi": r["top1_ci"][1],
                        **{f"top1_{c}": per[c]["top1"] for c in C.CATS}, **{f"n_{c}": per[c]["n"] for c in C.CATS},
                        **{f"chance_{c}": per[c]["chance"] for c in C.CATS}})
    for place in C.PLACES if not name.endswith("-last") else []:  # last-token pools share the token across lengths
        for k1, k2 in ((512, 1024), (1024, 2048), (512, 2048)):
            j1, j2 = keys.index(f"{place}/{k1}"), keys.index(f"{place}/{k2}")
            m = ~np.isnan(Z[j1]).any(1) & ~np.isnan(Z[j2]).any(1)
            s, dfr = C.same_row_cos(Z[j1][m], Z[j2][m], cats[m])
            lens.append({"rep": name, "family": family(name), "place": place, "k1": k1, "k2": k2, "n": int(m.sum()),
                         "same_row_cos": s, "other_row_cos": dfr})
    return met, ret, lens, grams


# ----------------------------------------------------------------------------------------------- CKA
def cka_tables(grams_main, args):
    out = []
    names = [n for n in MAIN if n in grams_main]
    rng = np.random.default_rng(C.SEED)
    for key in MAIN_KEYS:
        ms = {n: grams_main[n][key][0] for n in names}
        common = np.logical_and.reduce([ms[n] for n in names])
        Gs = {}
        for n in names:
            m, G = grams_main[n][key]
            pos = np.flatnonzero(m)
            keep = np.isin(pos, np.flatnonzero(common))
            Gs[n] = G[np.ix_(keep, keep)]
        n_rows = int(common.sum())
        subs = [np.sort(rng.choice(n_rows, int(0.8 * n_rows), replace=False)) for _ in range(args.sub)] \
            if key in CKA_RANGE_KEYS else []
        for i, a in enumerate(names):
            for b in names[i + 1:]:
                v = C.cka_gram(Gs[a], Gs[b])
                rec = {"place": key.split("/")[0], "k": int(key.split("/")[1]), "a": a, "b": b, "n": n_rows, "cka": v}
                if subs:
                    sv = [C.cka_gram(Gs[a][np.ix_(s, s)], Gs[b][np.ix_(s, s)]) for s in subs]
                    rec["sub80_lo"], rec["sub80_hi"] = float(np.quantile(sv, .025)), float(np.quantile(sv, .975))
                out.append(rec)
    return pd.DataFrame(out)


# ----------------------------------------------------------------------------------------------- checks + tables
def checks():
    c = {}
    for f in sorted((C.OUT / "feats").glob("u*m-*.npz")):
        z = np.load(f, allow_pickle=True)
        cov = z["coverage"]
        ok = ~np.isnan(cov)
        c[f.stem] = {"windows": int(ok.sum()), "coverage_mean": float(np.nanmean(cov)),
                     "coverage_min": float(np.nanmin(cov)), "share_cov_below_0.98": float((cov[ok] < 0.98).mean()),
                     "truncated_windows": int(z["trunc"].sum()), "ntok_median": float(np.median(z["ntok"][ok]))}
    for f in sorted((C.OUT / "sae").glob("L*_eval.json")):  # SAE (L18_eval) and MLP (L18_mlp_eval)
        c[f"sae_{f.stem}"] = json.loads(f.read_text())
    return c


def fmt_tables(met, ret, lens, cka):
    L = []
    mm = met[met.rep.isin(MAIN)]
    for k in C.LENGTHS:
        L.append(f"\n### M1-M4 at k = {k} (η² [95 % basic-bootstrap CI] · nearest-centroid acc · PR within · cos same / diff domain)\n")
        L.append("| rep | " + " | ".join(C.PLACES) + " |")
        L.append("|---|" + "---|" * len(C.PLACES))
        for r in MAIN:
            cells = []
            for p in C.PLACES:
                q = mm[(mm.rep == r) & (mm.place == p) & (mm.k == k)]
                if q.empty:
                    cells.append("")
                    continue
                q = q.iloc[0]
                cells.append(f"{q.eta2:.3f} [{q.eta2_lo:.3f}, {q.eta2_hi:.3f}] · {q.nc_acc:.3f} · {q.pr_within:.1f}"
                             f" · {q.cos_same_domain:.3f}/{q.cos_diff_domain:.3f}")
            if any(cells):
                L.append(f"| {r} | " + " | ".join(cells) + " |")
    rr = ret[ret.rep.isin(MAIN)]
    L.append("\n### M5 retrieval top-1 (chance) [n pairs]\n")
    pairs = [f"{a}~{b}" for a, b in C.PAIRS]
    L.append("| rep | " + " | ".join(f"{p} k={k}" for k in C.LENGTHS for p in pairs) + " |")
    L.append("|---|" + "---|" * (len(pairs) * len(C.LENGTHS)))
    for r in MAIN:
        cells = []
        for k in C.LENGTHS:
            for p in pairs:
                q = rr[(rr.rep == r) & (rr.pair == p) & (rr.k == k)]
                cells.append("" if q.empty else f"{q.iloc[0].top1:.3f} ({q.iloc[0].chance:.3f}) [{q.iloc[0].n}]")
        if any(cells):
            L.append(f"| {r} | " + " | ".join(cells) + " |")
    ll = lens[lens.rep.isin(MAIN)]
    L.append("\n### M6 same-row cosine between lengths (other-row cosine), domain-centered\n")
    L.append("| rep | " + " | ".join(f"{p} {a}-{b}" for p in C.PLACES for a, b in ((512, 1024), (1024, 2048))) + " |")
    L.append("|---|" + "---|" * (len(C.PLACES) * 2))
    for r in MAIN:
        cells = []
        for p in C.PLACES:
            for a, b in ((512, 1024), (1024, 2048)):
                q = ll[(ll.rep == r) & (ll.place == p) & (ll.k1 == a) & (ll.k2 == b)]
                cells.append("" if q.empty else f"{q.iloc[0].same_row_cos:.3f} ({q.iloc[0].other_row_cos:.3f})")
        if any(cells):
            L.append(f"| {r} | " + " | ".join(cells) + " |")
    if not cka.empty:
        for key in CKA_RANGE_KEYS:
            p, k = key.split("/")
            q = cka[(cka.place == p) & (cka.k == int(k))]
            names = [n for n in MAIN if n in set(q.a) | set(q.b)]
            L.append(f"\n### M7 debiased linear CKA at {key} (n = {q.n.iloc[0] if len(q) else 0})\n")
            L.append("| | " + " | ".join(names) + " |")
            L.append("|---|" + "---|" * len(names))
            for a in names:
                cells = []
                for b in names:
                    if a == b:
                        cells.append("1")
                        continue
                    v = q[((q.a == a) & (q.b == b)) | ((q.a == b) & (q.b == a))]
                    cells.append(f"{v.iloc[0].cka:.2f}" if len(v) else "")
                L.append(f"| {a} | " + " | ".join(cells) + " |")
    return "\n".join(L) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="T,U,S,M")
    ap.add_argument("--boot", type=int, default=200)
    ap.add_argument("--sub", type=int, default=100)
    args = ap.parse_args()
    RES.mkdir(parents=True, exist_ok=True)
    ids, cats = probe_ids()
    win = pd.read_parquet(C.OUT / "windows.parquet")
    win_by_key = {k: g.set_index("id") for k, g in win.groupby("key")}  # short share: over existing windows
    win_by_key["ids"] = ids
    assert all(k in win_by_key for k in MAIN_KEYS)
    reps = load_reps(ids, args.only.split(","))
    print(f"{len(reps)} representations: {', '.join(reps)}", flush=True)
    met, ret, lens, grams_main = [], [], [], {}
    for name, x in reps.items():
        a, b, c, g = analyze_rep(name, x, cats, win_by_key, args)
        met += a
        ret += b
        lens += c
        if name in MAIN:
            grams_main[name] = g
        print(f"{name}: done", flush=True)
    met, ret, lens = pd.DataFrame(met), pd.DataFrame(ret), pd.DataFrame(lens)
    cka = cka_tables(grams_main, args)
    met.to_csv(RES / "metrics.csv", index=False)
    ret.to_csv(RES / "retrieval.csv", index=False)
    lens.to_csv(RES / "lengths.csv", index=False)
    cka.to_csv(RES / "cka.csv", index=False)
    ch = checks()
    (RES / "checks.json").write_text(json.dumps(ch, indent=1))
    tables = fmt_tables(met, ret, lens, cka)
    (RES / "tables.md").write_text(tables)
    summary = {"n_rows": len(ids), "per_cat": pd.Series(cats).value_counts().to_dict(), "reps": list(reps),
               "main": [m for m in MAIN if m in reps], "boot": args.boot, "sub": args.sub, "checks": ch}
    (RES / "summary.json").write_text(json.dumps(summary, indent=1))
    print(tables)


if __name__ == "__main__":
    main()
