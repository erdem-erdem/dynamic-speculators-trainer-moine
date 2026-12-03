"""Build reporting/dflash/pages/longhorizon/index.html from template.html + the measured data (2026-12-02).

Data: length histograms (`lengths/hist.json`), thinking eval-set lengths (`evals_think/summary.json`) and the base
drafter drift curves (`drift_base/summary.json`, and `drift_nemotron/summary.json` when present). Writes `data.json` beside the page and inlines it.
"""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
LH = ROOT / "output/dflash-lora/longhorizon"
PAGE = ROOT / "reporting/dflash/pages/longhorizon"


def drift(path):
    dr = json.loads(path.read_text())
    keep = {k: [{c: r[c] for c in ("bin", "tau", "tconf", "rows", "se")} for r in v] for k, v in dr["curves"].items()}
    return {"bin": dr["bin"], "rows": dr["rows"], "blocks": dr["blocks"], "curves": keep, "slopes": dr["slopes"],
            "phase": dr["phase"]}


def main():
    h = json.loads((LH / "lengths/hist.json").read_text())
    ev = json.loads((LH / "evals_think/summary.json").read_text())
    data = {**h, "evals": ev, "drift": drift(LH / "drift_base/summary.json")}
    if (LH / "drift_nemotron/summary.json").exists():
        data["drift_nemotron"] = drift(LH / "drift_nemotron/summary.json")
    s = json.dumps(data, separators=(",", ":"))
    (PAGE / "data.json").write_text(s)
    t = (PAGE / "template.html").read_text()
    def part(name):
        return (PAGE / name).read_text() if (PAGE / name).exists() else ""

    out = t.replace("__DATA__", s).replace("__LENNOTES__", part("lennotes.html"))
    out = out.replace("__NEMNOTES__", part("nemnotes.html"))
    (PAGE / "index.html").write_text(out)
    print(f"index.html: {len(t) + len(s):,} bytes")


if __name__ == "__main__":
    main()
