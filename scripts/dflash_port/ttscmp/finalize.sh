#!/usr/bin/env bash
# TTSCMP finalize (2026-12-05): after the --stop-at time, wait for every harness / P5 process to finish its last
# row, consolidate leftover partial files, merge, analyse, build both pages. Publishing is done by hand afterwards.
#   setsid nohup scripts/dflash_port/ttscmp/finalize.sh > output/dflash-lora/ttscmp/logs/finalize.log 2>&1 &
set -uo pipefail
cd "$(git rev-parse --show-toplevel)"
STOP_AT=$(cat output/dflash-lora/ttscmp/logs/harness_stop_at.txt)
until [ "$(date +%s)" -ge "$STOP_AT" ]; do sleep 60; done
echo "[$(date -u +%T)] stop time; waiting for workers"
while pgrep -f "tts_harness.py run" > /dev/null; do sleep 30; done
while pgrep -f "live/p5.sh" > /dev/null; do sleep 30; done  # P5's calib step
echo "[$(date -u +%T)] workers done"
OUT=output/dflash-lora/ttscmp/eval/tts_base
for d in "$OUT"/*/P0_tts-lk-lr1e-05-s1; do
  if ls "$d"/.partial_shard*.json > /dev/null 2>&1; then  # a worker that did not write its shard file
    echo "consolidating leftover partials in $d"
    .venv/bin/python scripts/dflash_port/ttscmp/tts_harness.py prior --dir "$d"
  fi
done
.venv/bin/python scripts/dflash_port/ttscmp/tts_harness.py merge --out "$OUT"
CAL=output/dflash-lora/ttscmp/eval/calib
if [ -d "$CAL" ]; then
  .venv/bin/python scripts/dflash_port/ttscmp/tts_harness.py merge --out "$CAL" || true
  .venv/bin/python - <<'EOF'
import json
from pathlib import Path
d = Path("output/dflash-lora/ttscmp/analysis")
out = {p.stem.removeprefix("calib_"): json.loads(p.read_text())["table"] for p in sorted(d.glob("calib_*_*.json"))}
(d / "calib.json").write_text(json.dumps(out, indent=1))
print("calib:", list(out))
EOF
fi
.venv/bin/python scripts/dflash_port/ttscmp/analysis.py --resamples 2000 | tee output/dflash-lora/ttscmp/analysis/analysis.txt
.venv/bin/python scripts/dflash_port/longhorizon/build_page.py
.venv/bin/python scripts/dflash_port/lhtrain/build_page.py
echo "FINALIZE DONE $(date -u +%T)"
