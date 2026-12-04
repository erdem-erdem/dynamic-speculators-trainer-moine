#!/usr/bin/env bash
# LHTRAIN Track A (2026-12-04): ONE shared hidden-state extractor (vLLM, File backend) for all Track A trainers (D4).
# Each trainer requests its own rows; vLLM writes one file per request into SHARED and every trainer deletes only
# its own files (online_activations.py), so N trainers can share this server.
#   GPU=7 scripts/dflash_port/lhtrain/extractor.sh          # foreground; run under setsid nohup for a session
# Settings come from the A1 recipe (target path, served name, layers, shared dir, endpoint, provenance dir).
# Context 40,960 (the model maximum): the longest thinking row is 36,860 tokens + 1 generated. Chunked prefill is off (the File backend needs
# whole-request prefill), so max-num-batched-tokens must hold the longest request.
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
GPU="${GPU:?GPU=<index>}"
PORT="${PORT:-8000}"
MEM="${MEM:-0.85}"
SEQS="${SEQS:-128}"
BATCH_TOKENS="${BATCH_TOKENS:-65536}"
RECIPE="${RECIPE:-examples/dflash-lora/lhtrain/a1_amb_window.yaml}"
PY=.venv/bin/python
eval "$($PY - "$RECIPE" <<'PY'
import shlex, sys
from pathlib import Path
sys.path.insert(0, "scripts/dflash_port")
import run_arm
r = run_arm.resolve(Path(sys.argv[1]).resolve(), tier="think100k", output_root=Path("/tmp/lhtrain-resolve"),
                    wandb=False, store_mode=None, hub=False)
cfg, bank = r.cfg, r.bank
for k, v in {"TARGET": cfg.online.target_model_path, "SERVED": bank.models.target,
             "LAYERS": " ".join(map(str, bank.hidden_states.layer_ids[:-1])), "SHARED": cfg.online.shared_dir,
             "PROV": cfg.provenance_dir, "ENDPOINT": cfg.online.endpoint}.items():
    print(f"{k}={shlex.quote(str(v))}")
PY
)"
[[ "$ENDPOINT" == *":${PORT}/"* ]] || { echo "recipe endpoint $ENDPOINT does not use port $PORT"; exit 1; }
if [ -s "$PROV/vllm_command.txt" ]; then cp -r "$PROV" "$PROV-launch-$(date -u +%Y%m%dT%H%M%SZ)"; fi
rm -rf "$SHARED"; mkdir -p "$SHARED" "$PROV"
echo "[$(date -u +%T)] extractor GPU $GPU port $PORT layers [$LAYERS]+last shared $SHARED"
CUDA_VISIBLE_DEVICES="$GPU" exec .venv-vllm/bin/python scripts/launch_vllm.py train "$TARGET" \
  --target-layer-ids $LAYERS --include-last-layer \
  --hidden-states-backend file --hidden-states-path "$SHARED" \
  --strict-provenance --provenance-dir "$PROV" \
  -- --served-model-name "$SERVED" --host 127.0.0.1 --port "$PORT" --dtype bfloat16 \
  --max-model-len 40960 --max-num-batched-tokens "$BATCH_TOKENS" --max-num-seqs "$SEQS" \
  --gpu-memory-utilization "$MEM" --enforce-eager \
  --no-enable-prefix-caching --no-enable-chunked-prefill
