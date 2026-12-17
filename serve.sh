#!/usr/bin/env bash
# Serve Realtime1-mini-Thinker (NVFP4 W4A16) on one DGX Spark with vLLM-Omni.
# Every knob is an environment variable; DRY_RUN=1 prints the docker commands and starts nothing.
set -euo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)

MODEL_DIR=${MODEL_DIR:-$HOME/models/Realtime1-mini-Thinker-NVFP4-W4A16}
CONFIG=${CONFIG:-$HERE/config/thinker_spark.yaml}
HOST=${HOST:-127.0.0.1}
PORT=${PORT:-8000}
API_KEY=${API_KEY:-}
SERVED_NAME=${SERVED_NAME:-realtime1-mini-thinker}
THINKING=${THINKING:-1}                    # 0 = skip the <think> block by default (lowest voice latency)
CONTAINER=${CONTAINER:-realtime1-thinker}
IMAGE=${IMAGE:-realtime1-thinker-spark:vllm-f8d35134}
LM_HEAD_QUANT=${LM_HEAD_QUANT:-nvfp4}      # nvfp4 | fp8 | empty = BF16 lm_head
BOOT_TIMEOUT=${BOOT_TIMEOUT:-900}          # seconds; the first boot JIT-compiles kernels
EXTRA_ARGS=${EXTRA_ARGS:-}
EXTRA_DOCKER_ARGS=${EXTRA_DOCKER_ARGS:-}
DRY_RUN=${DRY_RUN:-0}

run() { if [[ $DRY_RUN == 1 ]]; then printf '%q ' "$@"; echo; else "$@"; fi; }

[[ -f $MODEL_DIR/config.json ]] || { echo "serve.sh: no model in $MODEL_DIR (run ./download.sh)" >&2; exit 1; }
[[ -f $CONFIG ]] || { echo "serve.sh: CONFIG not found: $CONFIG" >&2; exit 1; }
CFG_DIR=$(cd "$(dirname "$CONFIG")" && pwd)
[[ $HOST != 127.0.0.1 && -z $API_KEY ]] && echo "serve.sh: warning: HOST=$HOST with no API_KEY" >&2

# 1. Image: built once from ./docker (public vLLM nightly + vLLM-Omni + two small patches).
if ! docker image inspect "$IMAGE" >/dev/null 2>&1; then
  echo "serve.sh: building $IMAGE (pulls the ~28 GB vLLM base image the first time)"
  run docker build -t "$IMAGE" "$HERE/docker"
fi

# 2. Replace a container this script started earlier; never touch anything else.
if docker inspect "$CONTAINER" >/dev/null 2>&1; then
  if [[ $(docker inspect -f '{{index .Config.Labels "realtime1-thinker-spark"}}' "$CONTAINER") != 1 ]]; then
    echo "serve.sh: a container named $CONTAINER exists and was not started by serve.sh; set CONTAINER=..." >&2
    exit 1
  fi
  run docker rm -f "$CONTAINER"
fi

# 3. Launch.
args=(--omni --deploy-config "$CFG_DIR/$(basename "$CONFIG")" --host "$HOST" --port "$PORT"
      --served-model-name "$SERVED_NAME")
[[ $THINKING == 0 ]] && args+=(--default-chat-template-kwargs '{"enable_thinking": false}')
[[ -n $API_KEY ]] && args+=(--api-key "$API_KEY")
env_args=(-e VLLM_MARLIN_USE_ATOMIC_ADD=1)
[[ -n $LM_HEAD_QUANT ]] && env_args+=(-e "VLLM_TARGET_LM_HEAD_QUANT=$LM_HEAD_QUANT")
# shellcheck disable=SC2086
run docker run -d --init --name "$CONTAINER" --label realtime1-thinker-spark=1 --gpus all --net host --ipc host \
  "${env_args[@]}" -v "$MODEL_DIR:$MODEL_DIR:ro" -v "$CFG_DIR:$CFG_DIR:ro" $EXTRA_DOCKER_ARGS \
  "$IMAGE" vllm serve "$MODEL_DIR" "${args[@]}" $EXTRA_ARGS
[[ $DRY_RUN == 1 ]] && exit 0

# 4. Wait for the API, or show why the container died.
deadline=$((SECONDS + BOOT_TIMEOUT))
until curl -sf "http://127.0.0.1:$PORT/v1/models" ${API_KEY:+-H "Authorization: Bearer $API_KEY"} >/dev/null 2>&1; do
  if [[ -z $(docker ps -q -f "name=^${CONTAINER}$") ]]; then
    echo "serve.sh: $CONTAINER exited during boot:" >&2; docker logs --tail 40 "$CONTAINER" >&2; exit 1
  fi
  (( SECONDS < deadline )) || { echo "serve.sh: not up after ${BOOT_TIMEOUT}s (docker logs $CONTAINER)" >&2; exit 1; }
  sleep 5
done
echo "serve.sh: $SERVED_NAME up on $HOST:$PORT"
