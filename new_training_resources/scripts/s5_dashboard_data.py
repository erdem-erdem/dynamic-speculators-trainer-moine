"""Stage 5c: small CSVs behind the dataset dashboard (audit/dashboard/*.csv)."""
import json, re, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import pandas as pd
from common import ROOT, load_config, p

CFG = load_config()
S = json.load(open(ROOT / "audit" / "dataset_summary.json"))
out = ROOT / "audit" / "dashboard"
fin = p(CFG["paths"]["final"]) / "default"
parts = {sp: pd.read_parquet(fin / f"{sp}.parquet", columns=["id", "domain", "sub_domain", "prompt_tokens", "source_response_tokens"]) for sp in ["train", "validation", "test"]}
allf = pd.concat([d.assign(split=sp) for sp, d in parts.items()])
keys = sorted(CFG["sources"], key=len, reverse=True)
allf["src"] = allf.id.map(lambda s: next(k for k in keys if f"-{k}-" in s))
allf["unit"] = allf.src.replace({"magpie_300k": "magpie", "magpie_500k": "magpie"})

# domains
dc = allf.groupby(["domain", "split"]).size().unstack(fill_value=0)[["train", "validation", "test"]]
dc["total"] = dc.sum(axis=1)
dc["curated_pool"] = pd.Series(S["pool_per_domain"])
dc["quota"] = pd.Series(CFG["mixes"]["default"]["total_rows"])
dc.reset_index().to_csv(out / "domains.csv", index=False)

# sub-domains
sc = allf.groupby(["domain", "sub_domain", "split"]).size().unstack(fill_value=0)[["train", "validation", "test"]]
sc["total"] = sc.sum(axis=1)
tk = allf.groupby(["domain", "sub_domain"]).agg(prompt_tokens_median=("prompt_tokens", "median"),
                                                stored_response_tokens_median=("source_response_tokens", "median"))
sc = sc.join(tk).reset_index()
sc["key"] = sc.domain + "/" + sc.sub_domain
sc["curated_pool"] = sc.key.map(S["pool_per_sub_domain"])
sc.to_csv(out / "sub_domains.csv", index=False)

# per-source funnel
names = {"magpie": "Magpie 300K + 500K", "tulu_personas_if": "Tulu personas-IF", "numinamath": "NuminaMath-1.5",
         "magicoder_oss": "Magicoder-OSS", "kodcode": "KodCode-V1", "tulu_personas_code": "Tulu personas-code",
         "textbookreasoning": "TextbookReasoning", "opencharacter": "OpenCharacter", "synsql": "SynSQL-2.5M",
         "lean_workbook": "Lean Workbook", "datikz_v4": "DaTikZ-V4"}
in_default = allf.groupby("unit").size()
rows = []
for u, v in S["units"].items():
    r = v["rules"]
    rows.append({"source": names[u], "unit": u, "domain": v["domain"], "raw": v["raw"],
                 "after_source_filters": v["after_source_filters"], "after_cleaning": v["after_clean"],
                 "in_1m_dataset": int(in_default.get(u, 0)),
                 "removed_short_answer": r.get("E1", 0) + r.get("E2", 0) + (0 if u == "textbookreasoning" else r.get("E3", 0)),
                 "removed_script": r.get("script_removed", 0) + r.get("script_mostly_greek_cyrillic", 0),
                 "science_reserve_rows": r.get("E3_to_reserve_tier1", 0) + r.get("E3_to_reserve_tier2", 0)})
pd.DataFrame(rows).to_csv(out / "sources.csv", index=False)

# exports
ex = [{"dataset": k, "train": v["rows"]["train"], "validation": v["rows"]["validation"], "test": v["rows"]["test"],
       "total": v["total"], "cross_split_near_duplicates": v["leak_check"].get("cross_split_pairs", 0)}
      for k, v in S["exports"].items()]
pd.DataFrame(ex).to_csv(out / "exports.csv", index=False)
for f in sorted(out.glob("*.csv")):
    print(f.name, len(pd.read_csv(f))); print(pd.read_csv(f).head(3).to_string())
