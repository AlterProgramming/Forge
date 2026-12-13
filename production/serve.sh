#!/usr/bin/env bash
set -euo pipefail
: "${FORGE_API_KEY:?Set FORGE_API_KEY in the environment}"
: "${MODEL_PATH:?Set MODEL_PATH to an existing GGUF file}"
test -f "$MODEL_PATH"
MODEL_PATH="$(realpath "$MODEL_PATH")"
IMAGE="${FORGE_IMAGE:-ghcr.io/ggml-org/llama.cpp:server}"
NAME="${FORGE_CONTAINER:-forge-model}"
PORT="${FORGE_PORT:-8080}"
ALIAS="${FORGE_MODEL_ALIAS:-forge-primary}"
ARGS=()
if [[ "${FORGE_GPU:-0}" == 1 ]]; then
  ARGS+=(--gpus all)
fi
docker run -d --name "$NAME" --init --security-opt no-new-privileges \
  "${ARGS[@]}" -p "127.0.0.1:$PORT:8080" \
  -v "$MODEL_PATH:/models/model.gguf:ro" \
  -e LLAMA_API_KEY="$FORGE_API_KEY" \
  "$IMAGE" -m /models/model.gguf --host 0.0.0.0 --port 8080 \
  --alias "$ALIAS" --api-key "$FORGE_API_KEY" \
  -c "${FORGE_CONTEXT:-8192}" --parallel "${FORGE_PARALLEL:-4}" \
  -t "${FORGE_THREADS:-4}" -ngl "${FORGE_GPU_LAYERS:-0}" \
  --jinja --chat-template-kwargs '{"enable_thinking":false}'
