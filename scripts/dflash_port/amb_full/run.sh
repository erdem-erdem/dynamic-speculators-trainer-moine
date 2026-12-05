#!/usr/bin/env bash
# AMB core generator r64 on the full 6-domain dataset, ONLINE activations -- one command, safe to rerun (resumes).
#
#   scripts/dflash_port/amb_full/run.sh            # full: responses -> release -> train (3 ep) -> eval/test/OOD -> HF
#   SMOKE=1 scripts/dflash_port/amb_full/run.sh    # launcher smoke: n0001-102k release, 120 updates, test eval
#
# Plan and decisions: dflash_port/amb_full/PLAN.md. Everything logs under /workspace/yusuf/runs/amb_full/<kind>/.
# Phases (each skipped when already done, so a rerun after a crash / container restart continues):
#   1. preflight: venvs, models, credentials (W&B ~/.netrc or WANDB_API_KEY; HF token file or HF_TOKEN), disk, free
#      GPUs (refuses if a process it did not start holds GPU 0 or 1), host RAM;
#   2. responses (full only): selection, n0001 seed, 2 shards on GPU 0 / 1 (newmix/generate_responses.sh, resumable
#      2,000-row chunks), package -> datasets/dyn-spec-qwen3-8b-trajectories-v2/releases/n0002-full;
#   3. recipes + private HF repo; 4. training loop: vLLM extractor on EXTRACT_GPU (provenance next to the run), the
#      matrix (train -> eval -> test -> OOD v4) on TRAIN_GPU; on any failure the extractor is restarted and the matrix
#      rerun (completed entries skipped, training resumes from its last checkpoint), up to MAX_ATTEMPTS times;
#   5. publish (private) and post-hoc analyses (non-fatal); extractor stopped.
set -uo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$ROOT"
KIND=$([ "${SMOKE:-0}" = 1 ] && echo smoke_launcher || echo full)
RUN_ROOT="${RUN_ROOT:-/workspace/yusuf/runs/amb_full}"
DIR="$RUN_ROOT/$KIND"
mkdir -p "$DIR"
LOG="$DIR/launcher.log"
exec > >(tee -a "$LOG") 2>&1
exec 9> "$DIR/launcher.lock"
flock -n 9 || { echo "another run.sh ($DIR) is running"; exit 1; }
TRAIN_GPU="${TRAIN_GPU:-0}"
EXTRACT_GPU="${EXTRACT_GPU:-1}"
PORT="${PORT:-8000}"
MAX_ATTEMPTS="${MAX_ATTEMPTS:-30}"
# Extractor on its own GPU (PLAN §4): the store-fill flags used 0.40 / 128 / 8193 next to a training process; with a
# dedicated GPU more KV cache, sequences and batched tokens keep it busy. Not part of the run identity.
EXTRACT_MEM="${EXTRACT_MEM:-0.85}"
EXTRACT_SEQS="${EXTRACT_SEQS:-256}"
EXTRACT_BATCH_TOKENS="${EXTRACT_BATCH_TOKENS:-16384}"
RELEASE=n0002-full
WORK="output/dflash-lora/newmix/release-work/$RELEASE"
RELEASE_DIR="datasets/dyn-spec-qwen3-8b-trajectories-v2/releases/$RELEASE"
if [ "$KIND" = full ]; then
  RECIPE=examples/dflash-lora/amb_full/amb_r64_full.yaml
  MATRIX=examples/dflash-lora/matrices/amb_full_r64.yaml
  GENDIAG_INTERVAL_DEFAULT=250
  GENDIAG_SNAPSHOTS_DEFAULT=2500,10000,25000,50000,75000,100000,125000,150000,175000
  HUB_EVERY=5000; HUB_POLL=900
else
  RECIPE=examples/dflash-lora/amb_full/smoke_launcher_amb_r64.yaml
  MATRIX=examples/dflash-lora/matrices/amb_full_smoke.yaml
  GENDIAG_INTERVAL_DEFAULT=20
  GENDIAG_SNAPSHOTS_DEFAULT=40,80
  HUB_EVERY=40; HUB_POLL=60
fi
PY=.venv/bin/python
EXTRACTOR_PID="$DIR/extractor.pid"

log() { echo "[$(date -u +%F' '%T)] run.sh[$KIND]: $*"; }
die() { log "FATAL: $*"; exit 1; }

# ---------------------------------------------------------------------------------------------------- 1. preflight
preflight() {
  log "preflight (git $(git rev-parse --short HEAD))"
  for f in .venv/bin/python .venv-vllm/bin/python models/qwen3-8b/config.json examples/dflash-lora/machine.local.yaml; do
    [ -e "$f" ] || die "missing $f (run scripts/dflash_port/setup.sh)"
  done
  drafter=$(grep '^drafter_model_path:' examples/dflash-lora/machine.local.yaml | awk '{print $2}')
  [ -d "$drafter" ] || die "drafter missing: $drafter"
  if [ -z "${WANDB_API_KEY:-}" ] && ! grep -qs "api.wandb.ai" ~/.netrc; then
    die "no W&B credentials (/root resets on container restart): run 'wandb login' or export WANDB_API_KEY"
  fi
  if [ -z "${HF_TOKEN:-}" ] && [ ! -s ~/.cache/huggingface/token ]; then
    die "no HF credentials: run 'hf auth login' or export HF_TOKEN"
  fi
  $PY - <<'PY' || die "credential check failed"
import wandb
from huggingface_hub import HfApi
assert wandb.Api().viewer, "W&B"
print("credentials ok: HF", HfApi().whoami()["name"])
PY
  for mount in /workspace /tmp; do
    free=$(df -BG --output=avail "$mount" | tail -1 | tr -dc 0-9)
    [ "$free" -ge 150 ] || die "$mount has only ${free}G free (need 150G)"
  done
  # A trainer left over from a killed launcher must not run twice.
  if [ -s "$DIR/matrix.pid" ] && kill -0 "$(cat "$DIR/matrix.pid")" 2>/dev/null; then
    die "a matrix from an earlier launch is still running (pid $(cat "$DIR/matrix.pid")); stop it or wait"
  fi
  # GPUs: refuse if anything we did not start holds them (walk each GPU process's ancestors).
  ours=" $(cat "$DIR"/*.pid 2>/dev/null | tr '\n' ' ') "
  for gpu in "$TRAIN_GPU" "$EXTRACT_GPU"; do
    uuid=$(nvidia-smi --query-gpu=uuid --format=csv,noheader -i "$gpu")
    for pid in $(nvidia-smi --query-compute-apps=pid,gpu_uuid --format=csv,noheader | grep "$uuid" | cut -d, -f1); do
      p=$pid; mine=0
      for _ in 1 2 3 4 5 6 7 8; do
        case "$ours" in *" $p "*) mine=1; break;; esac
        p=$(ps -o ppid= -p "$p" 2>/dev/null | tr -d ' '); [ -z "$p" ] || [ "$p" -le 1 ] && break
      done
      [ $mine = 1 ] || die "GPU $gpu busy (pid $pid, not started by this launcher)"
    done
  done
  triton="output/dflash-lora/compiler-cache/triton"
  if [ -L "$triton" ]; then mkdir -p "$(readlink "$triton")"; fi
  log "preflight ok"
}

# ---------------------------------------------------------------------------------------------------- 2. responses
responses() {
  if [ -s "$RELEASE_DIR/release_stats.json" ]; then log "release $RELEASE packaged; skipping responses"; return; fi
  if [ ! -s "$WORK/subsets.json" ] || ! grep -q _train_rows "$WORK/subsets.json"; then
    log "selection"; $PY scripts/dflash_port/amb_full/build_full_release.py select > "$DIR/select.log" 2>&1 \
      || die "selection failed ($DIR/select.log)"
  fi
  $PY scripts/dflash_port/amb_full/build_full_release.py seed || die "seed failed"
  for attempt in 1 2 3 4 5; do
    log "responses attempt $attempt: 2 shards (GPU 0 port 8100, GPU 1 port 8101)"
    scripts/dflash_port/newmix/generate_responses.sh "$RELEASE" sample 0 8100 0/2 > "$DIR/responses_s0.log" 2>&1 &
    s0=$!; echo "$s0" > "$DIR/responses_s0.pid"
    scripts/dflash_port/newmix/generate_responses.sh "$RELEASE" sample 1 8101 1/2 > "$DIR/responses_s1.log" 2>&1 &
    s1=$!; echo "$s1" > "$DIR/responses_s1.pid"
    wait "$s0"; r0=$?; wait "$s1"; r1=$?
    rm -f "$DIR"/responses_s*.pid
    if [ $r0 = 0 ] && [ $r1 = 0 ] && grep -q "SHARD DONE 0/2" "$DIR/responses_s0.log" \
       && grep -q "SHARD DONE 1/2" "$DIR/responses_s1.log"; then break; fi
    log "responses attempt $attempt failed (s0=$r0 s1=$r1); retrying in 60 s (finished chunks are kept)"
    sleep 60
  done
  log "packaging"
  $PY scripts/dflash_port/amb_full/build_full_release.py package > "$DIR/package.log" 2>&1 \
    || die "package failed ($DIR/package.log; missing responses?)"
  log "release $RELEASE packaged: $(tr -d '\n ' < "$RELEASE_DIR/release_stats.json" | head -c 400)"
}

# ---------------------------------------------------------------------------------------------------- 3. recipes
recipes() {
  $PY scripts/dflash_port/amb_full/write_recipes.py "$([ "$KIND" = full ] && echo full || echo smoke)" \
    || die "write_recipes failed"
  $PY scripts/dflash_port/run_arm.py "$RECIPE" --tier x --mode train --output-root "$DIR/dryrun" --dry-run \
    > "$DIR/dryrun.json" 2>&1 || die "dry-run failed ($DIR/dryrun.json)"
  grep -q '"unresolved": \[\]' "$DIR/dryrun.json" || die "unresolved settings in $DIR/dryrun.json"
  repo=$(grep -m1 '^repo_id:' "$RECIPE" | awk '{print $2}')
  REPO="$repo" $PY - <<'PY' || die "HF repo creation failed"
import os
from huggingface_hub import HfApi
api = HfApi()
api.create_repo(os.environ["REPO"], repo_type="model", private=True, exist_ok=True)
info = api.model_info(os.environ["REPO"])
assert info.private, f"{os.environ['REPO']} exists and is PUBLIC; refusing to upload"
print("HF repo private:", os.environ["REPO"])
PY
}

# ---------------------------------------------------------------------------------------------------- 4. extractor
extractor_up() { curl -sf -m 5 "http://127.0.0.1:${PORT}/v1/models" > /dev/null; }

stop_extractor() {
  if [ -s "$EXTRACTOR_PID" ]; then
    pid=$(cat "$EXTRACTOR_PID")
    if kill -0 "$pid" 2>/dev/null; then
      log "stopping extractor pid $pid"
      pkill -TERM -P "$pid" 2>/dev/null; kill -TERM "$pid" 2>/dev/null
      for _ in $(seq 60); do kill -0 "$pid" 2>/dev/null || break; sleep 2; done
      pkill -KILL -P "$pid" 2>/dev/null; kill -KILL "$pid" 2>/dev/null
    fi
    rm -f "$EXTRACTOR_PID"
  fi
  # Wait for the GPU memory of the old server to be released.
  for _ in $(seq 60); do
    used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i "$EXTRACT_GPU")
    [ "$used" -lt 2000 ] && break; sleep 5
  done
}

start_extractor() {
  if extractor_up; then
    if [ -s "$EXTRACTOR_PID" ] && kill -0 "$(cat "$EXTRACTOR_PID")" 2>/dev/null; then return 0; fi
    die "port $PORT already serves something this launcher did not start"
  fi
  stop_extractor
  eval "$($PY - "$RECIPE" <<'PY'
import shlex, sys
from pathlib import Path
sys.path.insert(0, "scripts/dflash_port")
import run_arm
r = run_arm.resolve(Path(sys.argv[1]).resolve(), tier="x", output_root=Path("/tmp/amb-full-resolve"),
                    wandb=False, store_mode=None, hub=False)
cfg, bank = r.cfg, r.bank
for k, v in {"TARGET": cfg.online.target_model_path, "SERVED": bank.models.target,
             "LAYERS": " ".join(map(str, bank.hidden_states.layer_ids[:-1])), "SHARED": cfg.online.shared_dir,
             "PROV": cfg.provenance_dir, "ENDPOINT": cfg.online.endpoint}.items():
    print(f"{k}={shlex.quote(str(v))}")
PY
)" || die "cannot resolve extractor settings"
  [[ "$ENDPOINT" == *":${PORT}/"* ]] || die "recipe endpoint $ENDPOINT does not use port $PORT"
  # Each launch rewrites the provenance dir; keep the previous launch's record.
  if [ -s "$PROV/vllm_command.txt" ]; then cp -r "$PROV" "$PROV-launch-$(date -u +%Y%m%dT%H%M%SZ)"; fi
  rm -rf "$SHARED"; mkdir -p "$SHARED" "$PROV"
  elog="$DIR/extractor-$(date -u +%Y%m%dT%H%M%SZ).log"
  log "starting extractor on GPU $EXTRACT_GPU port $PORT layers [$LAYERS]+last; log $elog"
  CUDA_VISIBLE_DEVICES="$EXTRACT_GPU" setsid .venv-vllm/bin/python scripts/launch_vllm.py train "$TARGET" \
    --target-layer-ids $LAYERS --include-last-layer \
    --hidden-states-backend file --hidden-states-path "$SHARED" \
    --strict-provenance --provenance-dir "$PROV" \
    -- --served-model-name "$SERVED" --host 127.0.0.1 --port "$PORT" --dtype bfloat16 \
    --max-model-len 8193 --max-num-batched-tokens "$EXTRACT_BATCH_TOKENS" --max-num-seqs "$EXTRACT_SEQS" \
    --gpu-memory-utilization "$EXTRACT_MEM" --enforce-eager \
    --no-enable-prefix-caching --no-enable-chunked-prefill > "$elog" 2>&1 9>&- &
  echo $! > "$EXTRACTOR_PID"
  deadline=$((SECONDS + 2400))
  until extractor_up; do
    kill -0 "$(cat "$EXTRACTOR_PID")" 2>/dev/null || { tail -20 "$elog"; log "extractor exited"; return 1; }
    (( SECONDS < deadline )) || { log "extractor not ready in 40 min"; return 1; }
    sleep 10
  done
  log "extractor ready"
}

# ---------------------------------------------------------------------------------------------------- 4. HF snapshots
start_hub_sync() {
  if [ -s "$DIR/hub_sync.pid" ] && kill -0 "$(cat "$DIR/hub_sync.pid")" 2>/dev/null; then return; fi
  name=$(grep -m1 '^name:' "$RECIPE" | awk '{print $2}'); tier=$(grep -m1 '^tier:' "$MATRIX" | awk '{print $2}')
  repo=$(grep -m1 '^repo_id:' "$RECIPE" | awk '{print $2}')
  run_dir="$RUN_ROOT/$tier/$name/pretraining/$name"
  mkdir -p "$run_dir"
  prov=$(grep -m1 '^provenance_dir:' "$RECIPE" | awk '{print $2}')
  setsid $PY scripts/dflash_port/amb_full/hub_sync.py "$run_dir" "$repo" --every-updates "$HUB_EVERY" \
    --poll "$HUB_POLL" --extra "$GENDIAG_DIR" "$prov" >> "$DIR/hub_sync.log" 2>&1 9>&- &
  echo $! > "$DIR/hub_sync.pid"
  log "hub_sync started (every $HUB_EVERY updates -> $repo/training-snapshot)"
}

stop_hub_sync() {
  if [ -s "$DIR/hub_sync.pid" ]; then kill "$(cat "$DIR/hub_sync.pid")" 2>/dev/null; rm -f "$DIR/hub_sync.pid"; fi
}

# ---------------------------------------------------------------------------------------------------- 4. training
train_loop() {
  export GENDIAG_DIR="${GENDIAG_DIR:-$DIR/gendiag}"
  export GENDIAG_INTERVAL="${GENDIAG_INTERVAL:-$GENDIAG_INTERVAL_DEFAULT}"
  export GENDIAG_SNAPSHOTS="${GENDIAG_SNAPSHOTS:-$GENDIAG_SNAPSHOTS_DEFAULT}"
  mkdir -p "$GENDIAG_DIR"
  start_hub_sync
  stuck=0
  for attempt in $(seq "$MAX_ATTEMPTS"); do
    saved_before=$(grep -c "local checkpoint saved" "$DIR/matrix.log" 2>/dev/null)
    if ! start_extractor; then
      log "extractor start failed (attempt $attempt); retrying in 120 s"; stop_extractor; sleep 120; continue
    fi
    log "matrix attempt $attempt: $MATRIX on GPU $TRAIN_GPU (GENDIAG every $GENDIAG_INTERVAL)"
    # --no-hub: the trainer's own Hub backup needs a DFlash serving bundle (not implemented); hub_sync uploads.
    CUDA_VISIBLE_DEVICES="$TRAIN_GPU" $PY scripts/dflash_port/run_matrix.py "$MATRIX" --output-root "$RUN_ROOT" --no-hub \
      > >(tee -a "$DIR/matrix.log") 2>&1 &
    mpid=$!; echo "$mpid" > "$DIR/matrix.pid"
    wait "$mpid"; rc=$?
    rm -f "$DIR/matrix.pid"
    if [ $rc = 0 ]; then log "matrix complete"; return 0; fi
    if [ "$(grep -c "local checkpoint saved" "$DIR/matrix.log" 2>/dev/null)" = "$saved_before" ]; then
      stuck=$((stuck + 1))
    else
      stuck=0
    fi
    # A deterministic error (no new checkpoint in 3 attempts in a row) must not loop for days.
    [ "$stuck" -ge 3 ] && die "matrix failed 3 times in a row without a new checkpoint; see $DIR/matrix.log"
    log "matrix failed (exit $rc, attempt $attempt/$MAX_ATTEMPTS); restarting extractor and resuming in 60 s"
    stop_extractor; sleep 60
  done
  die "matrix failed $MAX_ATTEMPTS times; see $DIR/matrix.log"
}

# ---------------------------------------------------------------------------------------------------- 5. after
after() {
  # Final snapshot (training finished) before stopping the uploader.
  name=$(grep -m1 '^name:' "$RECIPE" | awk '{print $2}'); tier=$(grep -m1 '^tier:' "$MATRIX" | awk '{print $2}')
  repo=$(grep -m1 '^repo_id:' "$RECIPE" | awk '{print $2}')
  stop_hub_sync
  $PY scripts/dflash_port/amb_full/hub_sync.py "$RUN_ROOT/$tier/$name/pretraining/$name" "$repo" --once \
    --extra "$GENDIAG_DIR" >> "$DIR/hub_sync.log" 2>&1 || log "WARNING: final snapshot failed"
  stop_extractor
  log "publishing (private)"
  $PY scripts/dflash_port/push_matrix.py "$MATRIX" --visibility private --output-root "$RUN_ROOT" \
    > "$DIR/push.log" 2>&1 || log "WARNING: push failed ($DIR/push.log); rerun push_matrix.py by hand"
  [ "$KIND" = full ] && analyses
  log "ALL DONE"
}

# Post-hoc analyses (reading controls, posthoc_dynamics) against a live extractor: this run has no activation store.
# Each writes analysis_<a>.done on success and is skipped afterwards. ANALYSES_ONLY=1 run.sh reruns just these.
analyses() {
  if true; then
    tier=amb-full
    for a in controls posthoc; do
      if [ -s "$DIR/analysis_$a.done" ]; then continue; fi
      log "analysis $a"
      if [ $a = controls ]; then
        cmd=(scripts/dflash_port/gendiag/controls.py "$RECIPE" --tier "$tier" --split val --per-category 100
             --out "$DIR/analysis_controls.json")
      else
        cmd=(scripts/dflash_port/backbones/posthoc_dynamics.py "$RECIPE" --tier "$tier"
             --out "$DIR/analysis_posthoc.json")
      fi
      start_extractor || { log "WARNING: extractor for analyses failed"; break; }
      if GENDIAG_RUNS_ROOT="$RUN_ROOT" CUDA_VISIBLE_DEVICES="$TRAIN_GPU" $PY "${cmd[@]}" > "$DIR/analysis_$a.log" 2>&1; then
        date -u > "$DIR/analysis_$a.done"
      else
        log "WARNING: analysis $a failed ($DIR/analysis_$a.log); non-fatal"
      fi
    done
    stop_extractor
  fi
}

trap 'log "launcher exiting (status $?)"' EXIT
preflight
if [ "${ANALYSES_ONLY:-0}" = 1 ]; then analyses; log "analyses done"; exit 0; fi
[ "$KIND" = full ] && responses
recipes
train_loop
after
