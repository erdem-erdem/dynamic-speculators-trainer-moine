"""Build reporting/dflash/pages/longhorizon/index.html from template.html + the measured data (2026-12-02).

Data: length histograms (`lengths/hist.json`), thinking eval-set lengths (`evals_think/summary.json`) and the base
drafter drift curves (`drift_base/summary.json`, and `drift_nemotron/summary.json` when present). Writes `data.json` beside the page and inlines it.

2026-12-05 (TTSCMP): `data.models` adds every trained drafter (and Test-Time Speculation, once evaluated) to the two
"Does the base drafter drift?" charts. Curves are rebuilt from the per-row reasoning bins of each evaluation, with the
same views and rules as `drift.py summarize` (reasoning blocks only; fixed-H views keep rows whose reasoning reaches
H + 16 and positions < H; row-clustered SE):
  NEWMIX panel: the 2,210 drift-page rows (`ttscmp/eval/<model>/{lhnewmix,lhood}`);
  Nemotron panel: the held-out thinking test, 600 rows (`lhtrain/eval/<model>/test`), because the pilot rows are
  Track A training prompts.
"""

import json
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
LH = ROOT / "output/dflash-lora/longhorizon"
PAGE = ROOT / "reporting/dflash/pages/longhorizon"
TTSCMP = ROOT / "output/dflash-lora/ttscmp/eval"
LHTRAIN = ROOT / "output/dflash-lora/lhtrain/eval"
BLOCK = 16
CAP = 32768  # answers this long hit the generation cap (no end: often a repetition loop)
ANALYSIS = ROOT / "output/dflash-lora/ttscmp/analysis/analysis.json"

# key, label, CSS colour variable, dash, generator (P = 0 and 256), short label (line ends)
MODELS = [
    ("base", "base drafter", "--think", "", False, "base"),
    ("static102k", "static LoRA r64, 102K no-think data", "--ref1", "", False, "static 102K"),
    ("amb102k", "AMB generator r64, 102K no-think data", "--ref2", "5 4", True, "AMB 102K"),
    ("a2_static", "A2 static LoRA, thinking data", "--static", "", False, "A2 static"),
    ("a1_amb_window", "A1 AMB generator, window mean", "--a1", "", True, "A1 AMB window"),
    ("a3_amb_last", "A3 AMB generator, last token", "--a3", "", True, "A3 AMB last"),
    ("a4_big_window", "A4 big generator, window mean", "--a4", "", True, "A4 big window"),
    ("a5_big_last", "A5 big generator, last token", "--a5", "", True, "A5 big last"),
]
TTS = ("tts_base", "Test-Time Speculation (base drafter + TTS)", "--tts", "2 3", "P0_tts-lk-lr1e-05-s1", "TTS")


def drift(path):
    dr = json.loads(path.read_text())
    keep = {k: [{c: r[c] for c in ("bin", "tau", "tconf", "rows", "se")} for r in v] for k, v in dr["curves"].items()}
    return {"bin": dr["bin"], "rows": dr["rows"], "blocks": dr["blocks"], "curves": keep, "slopes": dr["slopes"],
            "phase": dr["phase"]}


def curve(rows, h=None):
    """Pooled reasoning τ per bin (+ row-clustered SE), as drift.py `curve`; fixed-H when h is given."""
    if h is not None:
        rows = [r for r in rows if r["think_end"] >= h + BLOCK]
    per_bin = defaultdict(list)  # bin -> [(sum, n)] per row
    for r in rows:
        for b, (s, n) in r["bins"]["reasoning"].items():
            if h is not None and int(b) >= h:
                continue
            per_bin[int(b)].append((s, n))
    out = []
    for b in sorted(per_bin):
        v = per_bin[b]
        s, n = sum(x for x, _ in v), sum(y for _, y in v)
        means = np.array([x / y for x, y in v])
        se = float(means.std(ddof=1) / np.sqrt(len(means))) if len(means) > 1 else 0.0
        out.append({"bin": b, "tau": round(s / n, 4), "rows": len(v), "se": round(se, 4)})
    return out


def views(rows, sets):
    """{view: curve} for the page's chips. `sets`: {set name: row filter by category prefix}."""
    res = {}
    for h in (4096, 8192, 16384):
        res[f"all/fixed{h}"] = curve(rows, h)
    for name, prefix in sets.items():
        sub = [r for r in rows if r["category"].startswith(prefix)]
        res[f"{name}/all"] = curve(sub)
        for cat in sorted({r["category"][len(prefix):] for r in sub}):
            res[f"{name}/{cat}"] = curve([r for r in sub if r["category"] == prefix + cat])
    return res


def read_rows(paths):
    rows = []
    for p in paths:
        if not p.exists():
            return None
        rows += json.loads(p.read_text())
    return rows


def model_curves():
    """data.models = {"newmix": {...}, "nemotron": {...}}: per model {label, color, dash, curves: {P: {view: curve}}}."""
    out = {"newmix": {}, "nemotron": {}}
    for key, label, color, dash, gen, short in MODELS:
        for panel in out:
            ps, psf = {}, {}
            for P in ((0, 256) if gen else (0,)):
                d = f"P{P}_recompute"
                if panel == "newmix":
                    rows = read_rows([TTSCMP / key / s / d / "rows.json" for s in ("lhnewmix", "lhood")])
                    sets = {"newmix": "newmix-", "ood": "ood-"}
                else:
                    rows = read_rows([LHTRAIN / key / "test" / d / "rows.json"])
                    sets = {"nemotron": ""}
                if rows:
                    ps[str(P)] = views(rows, sets)
                    psf[str(P)] = views([r for r in rows if r["resp_len"] < CAP], sets)
            if ps:
                out[panel][key] = {"label": label, "short": short, "color": color, "dash": dash, "generator": gen,
                                   "curves": ps, "curvesF": psf}
    key, label, color, dash, d, short = TTS
    totals = {"lhnewmix": 1200, "lhood": 1010, "test": 600}
    for panel, splits, sets in (("newmix", ("lhnewmix", "lhood"), {"newmix": "newmix-", "ood": "ood-"}),
                                ("nemotron", ("test",), {"nemotron": ""})):
        rows, cover = [], []
        for sp in splits:  # a split cut by the TTSCMP deadline holds a pseudo-random subset of its rows
            f = TTSCMP / key / sp / d / "rows.json"
            if f.exists():
                r = json.loads(f.read_text())
                rows += r
                if len(r) < totals[sp]:
                    cover.append(f"{'NEWMIX' if sp == 'lhnewmix' else 'OOD' if sp == 'lhood' else 'test'} "
                                 f"{len(r):,} of {totals[sp]:,} rows")
        if rows:
            out[panel][key] = {"label": label + (f" ({'; '.join(cover)})" if cover else ""), "short": short,
                               "color": color, "dash": dash, "generator": False,
                               "curves": {"0": views(rows, sets)},
                               "curvesF": {"0": views([r for r in rows if r["resp_len"] < CAP], sets)}}
    return out


def main():
    h = json.loads((LH / "lengths/hist.json").read_text())
    ev = json.loads((LH / "evals_think/summary.json").read_text())
    data = {**h, "evals": ev, "drift": drift(LH / "drift_base/summary.json")}
    if (LH / "drift_nemotron/summary.json").exists():
        data["drift_nemotron"] = drift(LH / "drift_nemotron/summary.json")
    data["models"] = model_curves()
    if ANALYSIS.exists():  # TTSCMP: live table + AL by output length (their server), harness summary
        a = json.loads(ANALYSIS.read_text())
        data["tts"] = {"live": a.get("live"), "live_curves": a.get("live_curves"), "coverage": a.get("coverage"),
                       "by_length": a.get("by_length"), "by_cap": a.get("by_cap"), "calib": a.get("calib")}
    s = json.dumps(data, separators=(",", ":"))
    (PAGE / "data.json").write_text(s)
    t = (PAGE / "template.html").read_text()
    def part(name):
        return (PAGE / name).read_text() if (PAGE / name).exists() else ""

    out = t.replace("__DATA__", s).replace("__LENNOTES__", part("lennotes.html"))
    out = out.replace("__NEMNOTES__", part("nemnotes.html")).replace("__TTSNOTES__", part("ttsnotes.html"))
    (PAGE / "index.html").write_text(out)
    print(f"index.html: {len(t) + len(s):,} bytes; models: "
          + ", ".join(f"{p}: {len(v)}" for p, v in data["models"].items()))


if __name__ == "__main__":
    main()
