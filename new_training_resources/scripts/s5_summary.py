"""Stage 5b: compact machine-readable summary (audit/dataset_summary.json) for docs and the dashboard."""
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import pandas as pd
from common import ROOT, load_config, p, read_json, write_json

CFG = load_config()
proc = p(CFG["paths"]["processed"])
UNIT_DOMAIN = {"magpie": "general_chat", "tulu_personas_if": "general_chat", "numinamath": "math",
               "magicoder_oss": "coding", "kodcode": "coding", "tulu_personas_code": "coding",
               "textbookreasoning": "science", "opencharacter": "persona_roleplay", "synsql": "formal_structured",
               "lean_workbook": "formal_structured", "datikz_v4": "formal_structured"}
units = {}
for u, d in UNIT_DOMAIN.items():
    s2 = read_json(proc / "stage2" / f"{u}.funnel.json"); s3 = read_json(proc / "stage3" / f"{u}.funnel.json")
    rules = read_json(proc / "stage3" / f"{u}.rules.json")
    raw = sum(v for k, v in s2.items() if k.endswith(": raw")) if u == "magpie" else list(s2.values())[0]
    units[u] = {"domain": d, "source": CFG["sources"][u if u != "magpie" else "magpie_300k"]["hf_id"] + (" + 500K" if u == "magpie" else ""),
                "raw": raw, "after_source_filters": s2["stage2_out"], "after_clean": list(s3.values())[-1], "rules": rules}
ds = read_json(proc / "pool" / "dedup_stats.json")
pool = {}
for k, v in ds["per_sub_domain"].items():
    d = k.split("/")[0]; pool[d] = pool.get(d, 0) + v
out = {"units": units, "pool_per_domain": pool, "pool_per_sub_domain": ds["per_sub_domain"],
       "dedup": {k: v for k, v in ds.items() if not isinstance(v, dict)}, "exports": {}}
for name in ["default", "default_x0.5", "full_pool"]:
    m = read_json(p(CFG["paths"]["final"]) / name / "manifest.json")
    if not m: continue
    c = {sp: sum(v.values()) for sp, v in m["counts"].items()}
    out["exports"][name] = {"rows": c, "total": sum(c.values()), "counts": m["counts"], "leak_check": m["leak_check"]}
tr = pd.read_parquet(p(CFG["paths"]["final"]) / "default" / "train.parquet", columns=["domain", "sub_domain", "prompt_tokens", "source_response_tokens"])
out["default_token_stats"] = {d: {"prompt_median": float(g.prompt_tokens.median()), "prompt_p90": float(g.prompt_tokens.quantile(.9)),
                                  "resp_median": float(g.source_response_tokens.dropna().median())} for d, g in tr.groupby("domain")}
write_json(ROOT / "audit" / "dataset_summary.json", out)
print(json.dumps({k: out[k] for k in ["pool_per_domain", "dedup"]}, indent=1))
for u, v in units.items(): print(f"{u:20s} {v['raw']:>10,} {v['after_source_filters']:>10,} {v['after_clean']:>10,}")
