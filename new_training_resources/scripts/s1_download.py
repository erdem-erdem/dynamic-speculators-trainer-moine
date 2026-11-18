"""Stage 1a: download raw source files into data/raw/{key}/ (resumable).

Usage: python scripts/s1_download.py [key ...]   (default: all sources in config)
Writes the resolved revision, license and gating info into inventory.json.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import load_config, p, update_inventory  # noqa: E402

from huggingface_hub import HfApi, snapshot_download  # noqa: E402


def main(keys: list[str]) -> None:
    cfg = load_config()
    api = HfApi()
    for key, src in cfg["sources"].items():
        if keys and key not in keys:
            continue
        info = api.dataset_info(src["hf_id"], revision=src.get("revision"))
        rev = info.sha
        card = info.card_data.to_dict() if info.card_data else {}
        dest = p(cfg["paths"]["raw"]) / key
        marker = dest / f".complete-{rev}"
        if marker.exists():
            print(f"[skip] {key} already downloaded at {rev}")
        else:
            print(f"[get ] {key} {src['hf_id']}@{rev} -> {dest}")
            snapshot_download(
                repo_id=src["hf_id"], repo_type="dataset", revision=rev,
                local_dir=dest, allow_patterns=src.get("allow_patterns"), max_workers=16,
            )
            marker.touch()
        files = {str(f.relative_to(dest)): f.stat().st_size
                 for f in dest.rglob("*") if f.is_file() and ".cache" not in f.parts
                 and not f.name.startswith(".complete")}
        update_inventory(
            key, hf_id=src["hf_id"], revision=rev, gated=info.gated, private=info.private,
            license=card.get("license"), raw_dir=str(dest.relative_to(p("."))), raw_files=files,
        )
    print("done")


if __name__ == "__main__":
    main(sys.argv[1:])
