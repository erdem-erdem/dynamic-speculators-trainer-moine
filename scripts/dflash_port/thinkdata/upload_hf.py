"""Upload release t0001-nemotron-100k to the private HF dataset repo erdem-erdem/dyn-spec-qwen3-8b-thinking-v1.

Token from the HF_TOKEN environment variable only (never written to disk). Uploads:
  releases/t0001-nemotron-100k/**                 the trajectory release (loader format), eval_splits.json, ood-v4/
  releases/t0001-nemotron-100k/generation/        selection, stats, per-row lengths, vLLM provenance per GPU
  README.md                                       dataset card
"""
import os
import shutil
import tempfile
from pathlib import Path

from huggingface_hub import HfApi

REPO = "erdem-erdem/dyn-spec-qwen3-8b-thinking-v1"
REL = "t0001-nemotron-100k"
ROOT = Path(__file__).resolve().parents[3]
TRAJ = ROOT / "datasets/dyn-spec-qwen3-8b-thinking-v1"
WORK = ROOT / "output/dflash-lora/thinkdata" / REL
GEN_FILES = ["selection.parquet", "selection_report.json", "stats.json", "stats_table.md", "lengths.parquet"]


def main():
    assert os.environ.get("HF_TOKEN"), "set HF_TOKEN"
    api = HfApi()
    api.create_repo(REPO, repo_type="dataset", private=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        gen = Path(tmp) / "generation"
        gen.mkdir()
        for f in GEN_FILES:
            shutil.copy(WORK / f, gen / f)
        for d in sorted((WORK / "provenance").glob("gpu*")):
            shutil.copytree(d, gen / "provenance" / d.name)
        shutil.copy(ROOT / "scripts/dflash_port/thinkdata/build_think_release.py", gen / "build_think_release.py")
        shutil.copy(ROOT / "scripts/dflash_port/thinkdata/generate.sh", gen / "generate.sh")
        api.upload_folder(repo_id=REPO, repo_type="dataset", folder_path=gen, path_in_repo=f"releases/{REL}/generation",
                          commit_message=f"{REL}: generation provenance and statistics")
    api.upload_file(repo_id=REPO, repo_type="dataset", path_or_fileobj=str(TRAJ / "README.md"), path_in_repo="README.md",
                    commit_message="dataset card")
    api.upload_large_folder(repo_id=REPO, repo_type="dataset", folder_path=str(TRAJ),
                            allow_patterns=[f"releases/{REL}/**"], private=True)
    files = api.list_repo_files(REPO, repo_type="dataset")
    print(f"{REPO}: {len(files)} files")


if __name__ == "__main__":
    main()
