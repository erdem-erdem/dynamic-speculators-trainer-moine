#!/usr/bin/env bash
# Push a store public, resuming after HF commit rate limits (128 commits / hour; 2026-11-20 the 24K push aborted
# twice with 429s). Reruns push_store.py (resumable) after a 35 min pause until <store>/hub.json exists; max 20 tries.
#   scripts/dflash_port/newmix/push_store_retry.sh STORE REPO
set -uo pipefail
cd "$(git rev-parse --show-toplevel)"
store="${1:?store}"; repo="${2:?repo}"
for attempt in $(seq 1 "${MAX_ATTEMPTS:-20}"); do
  echo "[$(date -u +%H:%M:%S)] attempt $attempt"
  HF_HUB_OFFLINE=0 nice -n 10 ionice -c3 .venv/bin/python scripts/dflash_port/push_store.py push "$store" \
    --repo "$repo" --visibility public --workers 8 && [ -f "$store/hub.json" ] && { echo "PUSH DONE"; cat "$store/hub.json"; exit 0; }
  echo "[$(date -u +%H:%M:%S)] attempt $attempt failed; waiting 35 min (rate limit)"
  sleep 2100
done
echo "PUSH FAILED after ${MAX_ATTEMPTS:-20} attempts"; exit 1
