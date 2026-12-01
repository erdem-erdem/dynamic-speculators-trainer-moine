#!/usr/bin/env bash
# AMB rank sweep (2026-12-01): one lane per GPU, train -> eval -> test -> OOD v4 per rank.
#
#   WANDB_API_KEY=... HF_TOKEN=... scripts/dflash_port/amb_rank/launch.sh [RANK ...]
#
# Credentials come from the environment only (never written to files; the box's
# ~/.cache/huggingface/token belongs to another account and is left alone).
# Rerunning resumes: completed matrix entries are skipped, training continues from
# checkpoint.pt (every 500 updates) with the same data order and W&B run id.
#
# Instrumentation (observation only; run identity unchanged), per run:
#   GENDIAG_DIR=$RUNS/gendiag/r<r>  probes every 250 updates (and 1..10);
#   generator snapshots at every validation point (500, 1000, ..., 17000) plus 100, 250,
#   so test/OOD can be evaluated at the best-validation update and rho/PR/wrong-input
#   measured over training; GENDIAG_TRAJECTORY=1 per-update loss-change allocation and
#   relative steps per parameter group, written per 250-update window.
set -euo pipefail
ROOT="$(git rev-parse --show-toplevel)"
cd "$ROOT"
: "${WANDB_API_KEY:?export WANDB_API_KEY (W&B key)}"
: "${HF_TOKEN:?export HF_TOKEN (erdem-erdem token)}"
RUNS=/workspace/yusuf/runs/amb_rank
ranks=("$@")
[ ${#ranks[@]} -eq 0 ] && ranks=(4 8 16 32 128 256 512 1024)
declare -A GPU=([4]=0 [8]=1 [16]=2 [32]=3 [128]=4 [256]=5 [512]=6 [1024]=7)
snaps="100,250"
for u in $(seq 500 500 17000); do snaps="$snaps,$u"; done
mkdir -p "$RUNS/lanes" "$RUNS/gendiag"
for r in "${ranks[@]}"; do
  gpu="${GPU[$r]:?no GPU for rank $r}"
  if nvidia-smi --query-compute-apps=pid --format=csv,noheader -i "$gpu" | grep -q .; then
    echo "GPU $gpu busy; not starting rank $r" >&2
    continue
  fi
  echo "rank $r -> GPU $gpu (log $RUNS/lanes/lane_r$r.log)"
  env VISIBILITY=private WANDB_API_KEY="$WANDB_API_KEY" HF_TOKEN="$HF_TOKEN" \
    GENDIAG_DIR="$RUNS/gendiag/r$r" GENDIAG_INTERVAL=250 GENDIAG_SNAPSHOTS="$snaps" \
    GENDIAG_TRAJECTORY=1 GENDIAG_PROBE_PER_CATEGORY=16 \
    setsid nohup scripts/dflash_port/run_lane.sh "$gpu" "$RUNS/lanes" \
    "examples/dflash-lora/matrices/amb_rank_r$r.yaml" >> "$RUNS/lanes/lane_r$r.log" 2>&1 < /dev/null &
done
