"""Shared helpers: config loading, paths, HF cache env, JSON state files.

Run every script from new_training_resources/ with:
    PYTHONPATH=.venv-curation/lib ../.venv/bin/python -I scripts/<script>.py
(-I is not used because scripts import each other; scripts/ is put on sys.path explicitly.)
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent  # new_training_resources/

os.environ.setdefault("HF_HUB_CACHE", str(ROOT / ".hf_cache" / "hub"))
os.environ.setdefault("HF_DATASETS_CACHE", str(ROOT / ".hf_cache" / "datasets"))


def load_config(path: str | Path | None = None) -> dict:
    with open(path or ROOT / "config.yaml") as f:
        return yaml.safe_load(f)


def p(rel: str | Path) -> Path:
    """Resolve a path relative to new_training_resources/."""
    rel = Path(rel)
    return rel if rel.is_absolute() else ROOT / rel


def read_json(path: Path, default=None):
    if path.exists():
        with open(path) as f:
            return json.load(f)
    return default


def write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False, default=str)
    tmp.replace(path)


def update_inventory(key: str, **fields) -> None:
    """Merge fields into inventory.json[key] (resumable, atomic)."""
    inv_path = ROOT / "inventory.json"
    inv = read_json(inv_path, {}) or {}
    inv.setdefault(key, {}).update(fields)
    write_json(inv_path, inv)
