"""Periodic private HF snapshot of a running DFlash training (the trainer's own Hub backup needs a serving bundle,
which DFlash runs do not have yet: `serving/bundle.py` NotImplementedError, so the trainer runs with --no-hub).

    python scripts/dflash_port/amb_full/hub_sync.py RUN_DIR REPO --every-updates 5000 [--poll 900] [--once]

Every `--poll` seconds: if the run's checkpoint.pt holds >= `--every-updates` more updates than the last upload (or
training finished), hard-link it with the run's provenance and logs into a temporary folder and upload it to
`REPO/training-snapshot/` (overwritten each time; the commit history keeps earlier ones). The repo must exist and be
private (refuses otherwise). A ledger `hub_sync.json` in RUN_DIR records every upload, so a restart continues.
"""

import argparse
import json
import shutil
import sys
import tempfile
import time
from pathlib import Path

import torch
from huggingface_hub import HfApi

FILES = ("train_command.txt", "speculators.patch", "configuration.json", "resolved_experiment.json", "metrics.json",
         "timing.json", "result.json")


def progress_of(checkpoint):
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    return int(saved["progress"])


def snapshot(run_dir, repo, api, extra, progress):
    with tempfile.TemporaryDirectory(prefix="hub-sync-", dir=run_dir) as tmp:
        folder = Path(tmp) / "training-snapshot"
        folder.mkdir()
        link = folder / "checkpoint.pt"
        try:
            link.hardlink_to(run_dir / "checkpoint.pt")
        except OSError:
            shutil.copy2(run_dir / "checkpoint.pt", link)
        if progress_of(link) != progress:  # replaced between the check and the link
            return False
        for name in FILES:
            if (run_dir / name).is_file():
                shutil.copy2(run_dir / name, folder / name)
        if (run_dir / "provenance").is_dir():
            shutil.copytree(run_dir / "provenance", folder / "provenance")
        for path in extra:
            path = Path(path)
            if path.is_file():
                shutil.copy2(path, folder / path.name)
            elif path.is_dir():
                shutil.copytree(path, folder / path.name, ignore=shutil.ignore_patterns("snapshots"))
        (folder / "snapshot.json").write_text(json.dumps({"completed_updates": progress, "time": time.time()}))
        api.upload_folder(repo_id=repo, repo_type="model", folder_path=str(folder),
                          path_in_repo="training-snapshot", commit_message=f"training snapshot at update {progress}")
    return True


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run_dir", type=Path)
    p.add_argument("repo")
    p.add_argument("--every-updates", type=int, default=5000)
    p.add_argument("--poll", type=int, default=900)
    p.add_argument("--extra", nargs="*", default=[], help="files / dirs uploaded alongside (e.g. gendiag, vLLM prov.)")
    p.add_argument("--once", action="store_true")
    args = p.parse_args()
    api = HfApi()
    if not api.model_info(args.repo).private:
        sys.exit(f"{args.repo} is public; refusing to upload")
    ledger_path = args.run_dir / "hub_sync.json"
    while True:
        ledger = json.loads(ledger_path.read_text()) if ledger_path.is_file() else {"uploads": []}
        last = ledger["uploads"][-1]["completed_updates"] if ledger["uploads"] else -1
        checkpoint = args.run_dir / "checkpoint.pt"
        if checkpoint.is_file():
            try:
                progress = progress_of(checkpoint)
                record = args.run_dir.parent.parent / "run_record_train.json"
                finished = record.is_file() and json.loads(record.read_text()).get("status") == "completed"
                if progress > last and (progress - last >= args.every_updates or finished or last < 0):
                    if snapshot(args.run_dir, args.repo, api, args.extra, progress):
                        ledger["uploads"].append({"completed_updates": progress, "time": time.time()})
                        ledger_path.write_text(json.dumps(ledger, indent=1))
                        print(f"[{time.strftime('%F %T')}] uploaded snapshot at update {progress}", flush=True)
            except Exception as exc:  # noqa: BLE001 -- transient Hub / file errors: retry next poll
                print(f"[{time.strftime('%F %T')}] snapshot failed: {type(exc).__name__}: {exc}", flush=True)
        if args.once:
            return
        time.sleep(args.poll)


if __name__ == "__main__":
    main()
