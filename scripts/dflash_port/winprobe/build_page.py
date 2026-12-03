"""WINPROBE page (2026-12-03): collect every number the page shows from output/dflash-lora/winprobe/ into
reporting/dflash/pages/winprobe/data.json, which the page (index.html, hand-written) fetches.

    python build_page.py

The page computes nothing new; it only reads these files (results CSVs, SAE/MLP eval JSONs, prepare.json).
"""

import json

import pandas as pd

import analyze as A
import common as C

PAGE = C.ROOT / "reporting/dflash/pages/winprobe"
RES = C.OUT / "results"
LAYER_MEANS = [f"T-L{l}-mean" for l in C.TARGET_LAYERS]
U_LAYERS = [f"U{m}-{mode}-L{l}" for m in (150, 380) for mode in ("win", "ctx") for l in (12, 18, 24)]
KEEP = list(dict.fromkeys(A.MAIN + LAYER_MEANS + U_LAYERS))


def rec(df, cols, nd=4):
    out = df[cols].copy()
    for c in cols:
        if out[c].dtype.kind == "f":
            out[c] = out[c].round(nd)
    return json.loads(out.to_json(orient="records"))


def main():
    met = pd.read_csv(RES / "metrics.csv")
    ret = pd.read_csv(RES / "retrieval.csv")
    lens = pd.read_csv(RES / "lengths.csv")
    cka = pd.read_csv(RES / "cka.csv")
    cmp_ = pd.read_csv(RES / "compare.csv")
    wh = pd.read_csv(RES / "whiten.csv")
    prep = json.loads((C.OUT / "prepare.json").read_text())
    gate = {}
    for L in (18, 34):
        for kind, stem in (("sae", f"L{L}"), ("mlp", f"L{L}_mlp")):
            ev = json.loads((C.OUT / "sae" / f"{stem}_eval.json").read_text())
            for k, v in ev.items():
                if isinstance(v, dict) and "fvu" in v:
                    gate[f"{kind}-L{L}-{k}"] = {"fvu": round(v["fvu"], 4), "rec": round(v["ce"]["recovered"], 4),
                                                "dead": round(v.get("dead_share", 0), 5), "pass": v["gate_pass"],
                                                "ce": round(v["ce"]["sae"], 3), "clean": round(v["ce"]["clean"], 3),
                                                "abl": round(v["ce"]["mean_abl"], 3)}
    dom = ["math", "code", "stem", "chat"]
    data = {
        "prep": prep,
        "main": A.MAIN,
        "met": rec(met[met.rep.isin(KEEP)], ["rep", "place", "k", "n", "eta2", "eta2_lo", "eta2_hi", "nc_acc",
                                             "cos_same_domain", "cos_diff_domain", "pr_within", "short_share"]),
        "ret": rec(ret[ret.rep.isin(KEEP)], ["rep", "pair", "k", "n", "top1", "top1_lo", "top1_hi", "mrr", "chance"]
                   + [f"top1_{d}" for d in dom] + [f"n_{d}" for d in dom]),
        "len": rec(lens[lens.rep.isin(A.MAIN)], ["rep", "place", "k1", "k2", "same_row_cos", "other_row_cos"]),
        "cka": rec(cka[(cka.k == 1024) & cka.a.isin(A.MAIN) & cka.b.isin(A.MAIN)],
                   ["place", "a", "b", "cka", "sub80_lo", "sub80_hi"]),
        "cmp": rec(cmp_, ["a", "b", "pair", "k", "n", "top1_a", "top1_b", "diff", "lo", "hi"]),
        "wh": rec(wh, ["rep", "pair", "k", "n", "top1_raw", "top1_white", "lo_white", "hi_white", "var_top1",
                       "var_top10"]),
        "gate": gate,
    }
    PAGE.mkdir(parents=True, exist_ok=True)
    js = json.dumps(data, separators=(",", ":"))
    (PAGE / "data.json").write_text(js)
    print(f"data.json {len(js) / 1e3:.0f} KB")


if __name__ == "__main__":
    main()
