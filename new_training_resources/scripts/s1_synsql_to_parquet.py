"""Stage 1 helper: convert SynSQL data.json (9.4 GB) once into data/raw/synsql/data.parquet
(all columns, plus _row), and tables.json into tables.parquet (db_id, ddls joined). Resumable."""
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import load_config, p
import pandas as pd

d = p(load_config()["paths"]["raw"]) / "synsql"
out = d / "data.parquet"
if not out.exists():
    with open(d / "data.json") as f:
        rows = json.load(f)
    df = pd.DataFrame(rows); del rows
    df["_row"] = range(len(df))
    df.to_parquet(out, index=False)
    print("data rows", len(df), list(df.columns))
tout = d / "tables.parquet"
if not tout.exists():
    with open(d / "tables.json") as f:
        t = json.load(f)
    print("table keys", list(t[0].keys()))
    tdf = pd.DataFrame({"db_id": [x["db_id"] for x in t], "schema": ["\n\n".join(x["ddls"]) for x in t]})
    tdf.to_parquet(tout, index=False)
    print("dbs", len(tdf))
