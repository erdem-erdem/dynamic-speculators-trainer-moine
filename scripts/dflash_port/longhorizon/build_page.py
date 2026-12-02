"""Build reporting/dflash/pages/longhorizon/index.html from template.html + the measured data (2026-12-02).

Data: length histograms (`lengths/hist.json`), thinking eval-set lengths (`evals_think/summary.json`) and the base
drafter drift curves (`drift_base/summary.json`). Writes `data.json` beside the page and inlines it.
"""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
LH = ROOT / "output/dflash-lora/longhorizon"
PAGE = ROOT / "reporting/dflash/pages/longhorizon"


def main():
    h = json.loads((LH / "lengths/hist.json").read_text())
    ev = json.loads((LH / "evals_think/summary.json").read_text())
    dr = json.loads((LH / "drift_base/summary.json").read_text())
    keep = {k: [{c: r[c] for c in ("bin", "tau", "tconf", "rows", "se")} for r in v] for k, v in dr["curves"].items()}
    data = {**h, "evals": ev, "drift": {"bin": dr["bin"], "rows": dr["rows"], "blocks": dr["blocks"], "curves": keep,
                                         "slopes": dr["slopes"], "phase": dr["phase"]}}
    s = json.dumps(data, separators=(",", ":"))
    (PAGE / "data.json").write_text(s)
    t = (PAGE / "template.html").read_text()
    notes = (PAGE / "lennotes.html").read_text() if (PAGE / "lennotes.html").exists() else ""
    (PAGE / "index.html").write_text(t.replace("__DATA__", s).replace("__LENNOTES__", notes))
    print(f"index.html: {len(t) + len(s):,} bytes")


if __name__ == "__main__":
    main()
