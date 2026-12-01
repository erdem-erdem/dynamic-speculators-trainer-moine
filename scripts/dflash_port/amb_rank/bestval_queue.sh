#!/usr/bin/env bash
# AMB rank sweep: after each rank's analysis (controls + posthoc), evaluate test + OOD v4 at its best-validation
# update (max validation full_acc, as aggregate.py) when that is not the final update. On GPU 0, once the r64
# reference posthoc is done, a path check: AMB r64's final checkpoint through the same pseudo-run route must
# reproduce its published test tau (6.218).
#   setsid nohup scripts/dflash_port/amb_rank/bestval_queue.sh > /workspace/yusuf/runs/amb_rank/analysis/bestval_queue.log 2>&1 &
set -uo pipefail
cd "$(git rev-parse --show-toplevel)"
RUNS=/workspace/yusuf/runs/amb_rank
Q=$RUNS/analysis/queue.log
declare -A GPU=([4]=0 [8]=1 [16]=2 [32]=3 [128]=4 [256]=5 [512]=6 [1024]=7)
best() {  # best-validation update of a finished run
  .venv/bin/python - "$1" <<'E'
import json, sys
from pathlib import Path
m = json.loads(next(Path(f"/workspace/yusuf/runs/dflash/newmix100k/{sys.argv[1]}").glob("pretraining/*/metrics.json")).read_text())
pts = [(h["contexts"]["1"]["full_acc"], h["update"]) for h in m]
print(max(pts, key=lambda p: p[0])[1], pts[-1][1])
E
}
one() {
  local r=$1 name=newmix100k-amb-attn-r$1-3ep-kl-pt256
  until grep -q "r$r posthoc exit" "$Q" 2>/dev/null; do sleep 300; done
  read -r u final < <(best "$name")
  echo "[$(date -u +%T)] r$r best validation update $u (final $final)"
  [ "$u" = "$final" ] && return
  scripts/dflash_port/amb_rank/bestval_eval.sh examples/dflash-lora/amb_rank/amb_r${r}_100k.yaml "$u" "${GPU[$r]}" \
    > "$RUNS/analysis/bestval_r$r.log" 2>&1
  echo "[$(date -u +%T)] r$r bestval exit=$?"
}
check64() {
  until grep -q "r64 posthoc exit" "$Q" 2>/dev/null; do sleep 300; done
  echo "[$(date -u +%T)] r64 path check (final checkpoint via pseudo run, test only)"
  SNAPSHOT=/workspace/yusuf/runs/dflash/newmix100k/newmix100k-amb-attn-r64-3ep-kl-pt256/pretraining/newmix100k-amb-attn-r64-3ep-kl-pt256/checkpoint.pt \
    scripts/dflash_port/amb_rank/bestval_eval.sh examples/dflash-lora/newmix/amb_r64_100k.yaml 17000 0 > "$RUNS/analysis/bestval_check64.log" 2>&1
  echo "[$(date -u +%T)] r64 path check exit=$?"
}
check64 &
for r in 4 8 16 32 128 256 512 1024; do one "$r" & done
wait
echo "[$(date -u +%T)] BESTVAL QUEUE DONE"
