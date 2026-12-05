"""Build reporting/dflash/pages/lhtrain/index.html from template.html + the LHTRAIN analysis (2026-12-05).

    .venv/bin/python scripts/dflash_port/lhtrain/analysis.py --resamples 2000   # first
    .venv/bin/python scripts/dflash_port/lhtrain/build_page.py

Reads output/dflash-lora/lhtrain/analysis/analysis.json (cells: τ, curves, AUG; pairs: Δ with CIs) and the training
histories in the run directories. Writes data.json beside the page and inlines it into index.html.
"""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
ANALYSIS = ROOT / "output/dflash-lora/lhtrain/analysis/analysis.json"
TTSCMP = ROOT / "output/dflash-lora/ttscmp/analysis/analysis.json"  # TTSCMP (2026-12-05): paired on the TTS rows
RUNS = Path("/workspace/yusuf/runs/dflash/think100k")
PAGE = ROOT / "reporting/dflash/pages/lhtrain"
HIST = {
    "A1 AMB window": "lhtrain-think100k-amb-attn-r64-wmean-1ep-kl",
    "A2 static": "lhtrain-think100k-static-lora-attn-r64-1ep-kl",
    "A3 AMB last": "lhtrain-think100k-amb-attn-r64-last-1ep-kl",
    "A4 big window": "lhtrain-think100k-generator-attn-r64-pt256-wmean-1ep-kl",
    "A5 big last": "lhtrain-think100k-generator-attn-r64-pt256-last-1ep-kl",
}


def r3(x):
    return None if x is None else round(x, 4)


def main():
    a = json.loads(ANALYSIS.read_text())
    cells = {}
    for split, cs in a["cells"].items():
        for name, c in cs.items():
            cells.setdefault(split, {})[name] = {
                "tau": r3(c["pooled"]), "macro": r3(c["macro"]), "reasoning": r3(c["reasoning"]),
                "curve": [r3(v) for v in c["curve"]], "rows": c["curve_rows"],
                **{k: r3(v) for k, v in c.items() if k.startswith("aug")},
            }
    pairs = {}
    for name, by in a["pairs"].items():
        for split, r in by.items():
            pairs.setdefault(split, {})[name] = {k: {"d": r3(v["d"]), "ci": [r3(x) for x in v["ci"]],
                                                     **({"rows": v["rows"]} if "rows" in v else {})}
                                                 for k, v in r.items()}
    hist = {}
    for label, run in HIST.items():
        found = sorted((RUNS / run).glob("pretraining/*/result.json"))
        if found:
            r = json.loads(found[0].read_text())
            hist[label] = {"points": [[e["update"], r3(e["contexts"]["1"]["eal"])] for e in r["history"]],
                           "params": r.get("trainable_parameters"), "hours": round(r["training_seconds"] / 3600, 2)}
    data = {"cells": cells, "pairs": pairs, "history": hist, "bin": a["bin"], "resamples": a["resamples"]}
    if TTSCMP.exists():
        t = json.loads(TTSCMP.read_text())
        tts = {}
        for split, cs in t["cells"].items():
            tts[split] = {"cells": {k: {"tau": r3(c["pooled"]), "reasoning": r3(c["reasoning"]),
                                        "curve": [r3(v) for v in c["curve"]], "rows": c["curve_rows"]}
                                    for k, c in cs.items()},
                          "pairs": {k: {m: {"d": r3(v["d"]), "ci": [r3(x) for x in v["ci"]]}
                                        for m, v in by[split].items() if m in ("pooled", "reasoning", "aug32k")}
                                    for k, by in t["pairs"].items() if split in by},
                          "coverage": t["coverage"].get(split)}
        data["tts"] = tts
    s = json.dumps(data, separators=(",", ":"))
    (PAGE / "data.json").write_text(s)
    t = (PAGE / "template.html").read_text()
    (PAGE / "index.html").write_text(t.replace("__DATA__", s))
    print(f"index.html: {len(t) + len(s):,} bytes")


if __name__ == "__main__":
    main()
