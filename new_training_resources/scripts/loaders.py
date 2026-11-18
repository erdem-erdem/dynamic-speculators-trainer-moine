"""Raw loaders: one function per source key -> pandas DataFrame with original columns
plus `_row` (original row index within the source, used for stable ids).

Raw files are read directly (parquet / json / jsonl) from data/raw/{key}/.
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq

from common import load_config, p


def _raw_dir(key: str) -> Path:
    return p(load_config()["paths"]["raw"]) / key


def _parquets(key: str, glob: str = "data/*.parquet") -> pd.DataFrame:
    files = sorted(_raw_dir(key).glob(glob))
    if not files:
        raise FileNotFoundError(f"{key}: no files for {glob}")
    df = pd.concat([pq.read_table(f).to_pandas() for f in files], ignore_index=True)
    df["_row"] = range(len(df))
    return df


def _jsonl(path: Path) -> pd.DataFrame:
    df = pd.read_json(path, lines=True, dtype=False)
    df["_row"] = range(len(df))
    return df


def _json(path: Path) -> pd.DataFrame:
    with open(path) as f:
        obj = json.load(f)
    if isinstance(obj, dict):  # dict-of-lists or dict-of-records
        obj = list(obj.values())[0] if len(obj) == 1 else obj
    df = pd.DataFrame(obj)
    df["_row"] = range(len(df))
    return df


def load_raw(key: str, **kw) -> pd.DataFrame:
    d = _raw_dir(key)
    if key in ("magpie_300k", "magpie_500k", "numinamath", "tulu_personas_code",
               "textbookreasoning"):
        return _parquets(key)
    if key == "kodcode":
        return _parquets(key, "data/train-*.parquet")
    if key == "datikz_v3":
        return _parquets(key, "data/train-*.parquet")
    if key == "magicoder_oss":
        return _jsonl(next(d.glob("*.jsonl")))
    if key == "opencharacter":
        return _jsonl(d / "synthetic_dialogue.jsonl")
    if key == "opencharacter_profiles":
        return _jsonl(p(load_config()["paths"]["raw"]) / "opencharacter" / "synthetic_character.jsonl")
    if key == "lean_workbook":
        return _json(d / "lean_workbook.json")
    if key == "lean_workbook_1009":
        return _parquets("lean_workbook", "wkbk_1009.parquet")
    if key == "synsql":
        return _json(d / "data.json")
    if key == "synsql_tables":
        return _json(p(load_config()["paths"]["raw"]) / "synsql" / "tables.json")
    raise KeyError(key)
