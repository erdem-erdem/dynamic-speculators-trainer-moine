"""Build the AMB full-data results page (reporting/dflash/pages/amb_full/index.html) from the run outputs.

    python scripts/dflash_port/amb_full/build_page.py

Reads: validation curves (metrics.json) of the full run and the 100K references, the compare_arms.py output
(output/dflash-lora/amb_full/compare_vs_100k.md), run facts (result.json, wandb.json, hub.json) and, when present,
the post-hoc analyses (analysis_controls.json, analysis_posthoc.json). Writes data.json next to the page and inlines
it into template.html.
"""

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
PAGE = ROOT / "reporting/dflash/pages/amb_full"
FULL = Path("/workspace/yusuf/runs/amb_full/amb-full/newmixfull-amb-attn-r64-3ep-kl-pt256")
LAUNCH = Path("/workspace/yusuf/runs/amb_full/full")
R100 = Path("/workspace/yusuf/runs/dflash/newmix100k")
ARMS = {
    "full": ("AMB r64, full 1.2M", FULL),
    "amb100k_r64": ("AMB r64, 100K", R100 / "newmix100k-amb-attn-r64-3ep-kl-pt256"),
    "amb100k_r512": ("AMB r512, 100K", R100 / "newmix100k-amb-attn-r512-3ep-kl-pt256"),
    "static100k_r64": ("Static LoRA r64, 100K", R100 / "newmix100k-static-lora-attn-r64-3ep-kl"),
}


def curve(run):
    path = next((run / "pretraining").glob("*/metrics.json"))
    return [[r["update"], r["contexts"]["1"]["full_acc"], r["contexts"]["1"]["eal"]] for r in json.loads(path.read_text())]


def parse_compare(text):
    """{split: {"tau": {arm: {cat: τ}}, "delta": {arm: {scope: [Δτ, lo, hi]}}}} from compare_arms.py Markdown."""
    out, split, arm = {}, None, None
    num = r"([+-]?\d+\.\d+)"
    for line in text.splitlines():
        m = re.match(r"=== (\w+)", line)
        if m:
            split = m.group(1)
            out[split] = {"tau": {}, "delta": {}, "cats": []}
            continue
        if split is None or not line.startswith("|"):
            continue
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if cells[0] == "Arm" and len(cells) > 2 and cells[1] == "":
            out[split]["cats"] = cells[2:]
        elif cells[0] in ARMS and len(cells) > 1 and cells[1] == "full_acc":
            arm = cells[0]
        elif cells[0] == "" and len(cells) > 1 and cells[1] == "τ" and arm:
            out[split]["tau"][arm] = dict(zip(out[split]["cats"], map(float, cells[2:]), strict=True))
        elif cells[0] in ARMS and len(cells) >= 4 and cells[1] not in ("full_acc", "") and cells[3].startswith("["):
            lo, hi = re.findall(num, cells[3])
            out[split]["delta"].setdefault(cells[0], {})[cells[1]] = [float(cells[2]), float(lo), float(hi)]
    return out


def main():
    result = json.loads(next((FULL / "pretraining").glob("*/result.json")).read_text())
    wandb = json.loads(next((FULL / "pretraining").glob("*/wandb.json")).read_text())
    hub = json.loads((LAUNCH / "push.log").read_text().strip().splitlines()[-1])
    data = {
        "curves": {k: {"label": v[0], "points": curve(v[1])} for k, v in ARMS.items()},
        "compare": parse_compare((ROOT / "output/dflash-lora/amb_full/compare_vs_100k.md").read_text()),
        "run": {
            "updates": result["completed_updates"],
            "training_h": result["training_seconds"] / 3600,
            "elapsed_h": result["elapsed_seconds"] / 3600,
            "preparation_h": result["preparation_seconds"] / 3600,
            "data_wait_h": result["data_wait_seconds"] / 3600,
            "validation_h": result["validation_seconds"] / 3600,
            "params": result["trainable_parameters"],
            "examples": result["completed_updates"] * 18,
            "wandb": wandb["url"],
            "hub": hub["url"],
            "extracted_tb": result["cache_end"]["extracted_bytes"] / 1e12,
            "extracted_tokens": result["cache_end"]["extracted_tokens"],
        },
        "analyses": {},
    }
    gd = ROOT / "output/dflash-lora/amb_full"
    if (gd / "gendiag_summary.json").is_file():
        probes = json.loads((gd / "gendiag_summary.json").read_text())["probes"]
        steps = json.loads((gd / "gendiag_steps.json").read_text())
        keep = lambda xs: [x for i, x in enumerate(xs) if i % 4 == 0 or i == len(xs) - 1]  # noqa: E731
        data["gendiag"] = {
            "probes": [[p["update"], p["dyn_ratio"], p["effective_rank"], p["centroid_accuracy"], p["mean_norm"]]
                       for p in keep(probes) if p["update"] >= 250],
            "gshare": [[s["update"], *(s["gshare"].get(r, 0.0) for r in ("reading", "trunk", "writing", "static"))]
                       for s in keep(steps) if s["update"] >= 250],
            # rank-sweep references (AMB r32 / r128 on 100K rows, final update 17,000; amb_rank/gendiag)
            "refs": {"r32": [0.2531, 1.0414, 0.4167], "r128": [0.3075, 2.1603, 0.7708]},
        }
    refs = {"amb100k_r64": ROOT / "output/dflash-lora/amb/controls/controls_100k.json",
            "amb100k_r512": ROOT / "output/dflash-lora/amb_rank/controls/controls_r512.json"}
    data["controls_refs"] = {k: json.loads(v.read_text())["summary"] for k, v in refs.items() if v.is_file()}
    data["posthoc_refs"] = {f"amb100k_r{r}": json.loads((ROOT / f"output/dflash-lora/amb_rank/posthoc/posthoc_r{r}.json").read_text())
                            for r in (64, 128, 512)}
    for name in ("controls", "posthoc"):
        path = LAUNCH / f"analysis_{name}.json"
        if path.is_file():
            blob_ = json.loads(path.read_text())
            data["analyses"][name] = blob_["summary"] if name == "controls" else blob_
    PAGE.mkdir(parents=True, exist_ok=True)
    blob = json.dumps(data, separators=(",", ":"))
    (PAGE / "data.json").write_text(blob)
    html = (PAGE / "template.html").read_text().replace("/*DATA*/null", blob.replace("</", "<\\/"))
    (PAGE / "index.html").write_text(html)
    print(PAGE / "index.html", len(html))


if __name__ == "__main__":
    main()
