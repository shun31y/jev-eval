#!/usr/bin/env bash
# Serve DJev (DiffusionGemma-26B-A4B fine-tune) as a Jev /v1/systemone endpoint on localhost.
#
#   scripts/serve_djev.sh [MODEL] [REVISION]
#   export DJEV_ENDPOINT=http://127.0.0.1:8011/v1/systemone
#
# vLLM v0.34.0 (separate venv .venv-vllm) + the structured-read example server of
# vLLM PR #57250, fetched at the same tag. Both listen on 127.0.0.1 only.
set -euo pipefail

MODEL=${1:-snowicarus/diffusiongemma-26b-djev-v10-step160}
REVISION=${2:-858cc14441718ff52ea4dd6c9491d5316cc9834f}
VLLM_TAG=v0.34.0
CANVAS=64
UPSTREAM_PORT=${UPSTREAM_PORT:-8010}
PORT=${PORT:-8011}
export HF_HUB_CACHE=${HF_HUB_CACHE:-/mnt/ssd2/shun/hf-cache/hub}   # checkpoints live on SSD
LOGDIR=${LOGDIR:-runs/serve}
mkdir -p "$LOGDIR" work

SERVER=work/structured_server-$VLLM_TAG.py
if [[ ! -f $SERVER ]]; then
  curl -fsSL "https://raw.githubusercontent.com/vllm-project/vllm/$VLLM_TAG/examples/features/structured_diffusion/structured_server.py" -o "$SERVER"
fi
sha256sum "$SERVER" | tee "$LOGDIR/structured_server.sha256"

SNAP=$(.venv-vllm/bin/python -c "from huggingface_hub import snapshot_download as s; print(s('$MODEL', revision='$REVISION'))")

.venv-vllm/bin/vllm serve "$SNAP" --served-model-name djev \
  --diffusion-config "{\"canvas_length\": $CANVAS}" --enable-prefix-caching \
  --host 127.0.0.1 --port "$UPSTREAM_PORT" \
  --max-model-len 32768 --limit-mm-per-prompt '{"image": 16}' \
  --gpu-memory-utilization "${GPU_MEM_UTIL:-0.85}" > "$LOGDIR/vllm.log" 2>&1 &
echo $! > "$LOGDIR/vllm.pid"

until curl -sf "http://127.0.0.1:$UPSTREAM_PORT/health" >/dev/null; do
  kill -0 "$(cat "$LOGDIR/vllm.pid")" 2>/dev/null || { echo "vllm exited; see $LOGDIR/vllm.log" >&2; exit 1; }
  sleep 5
done

.venv-vllm/bin/python "$SERVER" --upstream "http://127.0.0.1:$UPSTREAM_PORT" --tokenizer "$SNAP" --model djev \
  --canvas $CANVAS --host 127.0.0.1 --port "$PORT" > "$LOGDIR/structured.log" 2>&1 &
echo $! > "$LOGDIR/structured.pid"
echo "DJEV_ENDPOINT=http://127.0.0.1:$PORT/v1/systemone"
