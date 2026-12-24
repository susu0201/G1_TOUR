#!/usr/bin/env bash
# Unified launcher for G1 5090 Brain GPU Stack (llama-server + SenseVoice/CosyVoice2 + brain_server).
# Supports hot-switching VLM models:
#   ./scripts/g1_brain.sh start [qwen3_vl_8b|bonsai_27b|bonsai_27b_medium]
#   ./scripts/g1_brain.sh stop
#   ./scripts/g1_brain.sh status
#   ./scripts/g1_brain.sh logs
set -euo pipefail

ROOT="/home/swf/ROBOT/g1_tour_guide"
FROM_4090="/home/swf/ROBOT/from_4090"
CONTAINER="g1_tour_guide_brain"
IMAGE="g1_tour_guide:brain-cu128"
LOG_DIR="${ROOT}/logs/g1_brain"
mkdir -p "${LOG_DIR}"

cmd="${1:-status}"
vlm="${2:-qwen3_vl_8b}"

ensure_container() {
  if ! docker ps --filter "name=^/${CONTAINER}$" --format '{{.Names}}' | grep -qx "${CONTAINER}"; then
    if docker ps -a --filter "name=^/${CONTAINER}$" --format '{{.Names}}' | grep -qx "${CONTAINER}"; then
      docker start "${CONTAINER}" >/dev/null
    else
      docker run -d \
        --name "${CONTAINER}" \
        --network host \
        --shm-size 8g \
        --gpus all \
        -e AGIBOT_PROJECT_ROOT="${ROOT}" \
        -e AGIBOT_TOUR_GUIDE_ROOT="${ROOT}" \
        -e TZ=Asia/Shanghai \
        -e NO_PROXY="localhost,127.0.0.1,::1,192.168.1.0/24" \
        -e no_proxy="localhost,127.0.0.1,::1,192.168.1.0/24" \
        -v "${ROOT}:${ROOT}" \
        -v "${FROM_4090}:${FROM_4090}:ro" \
        -w "${ROOT}" \
        "${IMAGE}" \
        sleep infinity >/dev/null
    fi
  fi
}

stop_brain_procs() {
  if docker ps --filter "name=^/${CONTAINER}$" --format '{{.Names}}' | grep -qx "${CONTAINER}"; then
    docker exec "${CONTAINER}" bash -lc "
      pkill -TERM -f '[l]lama-server' 2>/dev/null || true
      pkill -TERM -f '[b]rain_server.speech_service' 2>/dev/null || true
      pkill -TERM -f '[u]vicorn brain_server.app' 2>/dev/null || true
    " || true
    sleep 1.5
    docker exec "${CONTAINER}" bash -lc "
      pkill -KILL -f '[l]lama-server' 2>/dev/null || true
      pkill -KILL -f '[b]rain_server.speech_service' 2>/dev/null || true
      pkill -KILL -f '[u]vicorn brain_server.app' 2>/dev/null || true
    " || true
  fi
}

case "${cmd}" in
  start)
    ensure_container
    stop_brain_procs

    case "${vlm}" in
      qwen3_vl_8b|qwen3|g1)
        MODEL_GGUF="${FROM_4090}/opt/g1-guide/models/Qwen3VL-8B-Instruct-Q4_K_M.gguf"
        MMPROJ_GGUF="${FROM_4090}/opt/g1-guide/models/mmproj-Qwen3VL-8B-Instruct-F16.gguf"
        PROFILE="qwen3_vl_8b_q4km"
        EXTRA_LLAMA_ARGS=""
        ;;
      bonsai_27b|bonsai|nothink)
        MODEL_GGUF="${FROM_4090}/agibot_x2_tour_guide/models/bonsai_27b/Ternary-Bonsai-2.5-27B-Q2_0.gguf"
        MMPROJ_GGUF="${FROM_4090}/agibot_x2_tour_guide/models/bonsai_27b/Ternary-Bonsai-2.5-27B-mmproj-Q8_0.gguf"
        PROFILE="modular_bonsai_27b_nothink"
        EXTRA_LLAMA_ARGS="--reasoning off --reasoning-budget 0"
        ;;
      bonsai_27b_medium|medium)
        MODEL_GGUF="${FROM_4090}/agibot_x2_tour_guide/models/bonsai_27b/Ternary-Bonsai-2.5-27B-Q2_0.gguf"
        MMPROJ_GGUF="${FROM_4090}/agibot_x2_tour_guide/models/bonsai_27b/Ternary-Bonsai-2.5-27B-mmproj-Q8_0.gguf"
        PROFILE="modular_bonsai_27b_medium"
        EXTRA_LLAMA_ARGS="--reasoning on --reasoning-effort medium"
        ;;
      *)
        echo "Unknown VLM preset: ${vlm} (use qwen3_vl_8b | bonsai_27b | bonsai_27b_medium)" >&2
        exit 2
        ;;
    esac

    echo "[g1_brain] Starting llama-server (vlm=${vlm}, profile=${PROFILE}) on :8110..."
    docker exec -d "${CONTAINER}" bash -lc \
      "exec llama-server \
        -m '${MODEL_GGUF}' \
        --mmproj '${MMPROJ_GGUF}' \
        -ngl 99 -fa on -c 8192 -np 1 --jinja --min-p 0 \
        ${EXTRA_LLAMA_ARGS} \
        --host 0.0.0.0 --port 8110 > '${LOG_DIR}/llama_server.log' 2>&1"

    echo "[g1_brain] Starting SeACo-Paraformer-large (hotwords+VAD) + CosyVoice2 speech_service on :8115..."
    docker exec -d "${CONTAINER}" bash -lc \
      "cd '${ROOT}' && \
       export AGIBOT_PROJECT_ROOT='${ROOT}' \
              AGIBOT_TOUR_GUIDE_ROOT='${ROOT}' \
              MODELSCOPE_CACHE='${ROOT}/models/modelscope_cache' \
              HF_HOME='${ROOT}/models/hf_cache' \
              ASR_ENGINE=paraformer \
              PARAFORMER_MODEL_DIR='${ROOT}/models/paraformer_contextual' \
              PARAFORMER_ENABLE_FSMN_VAD=1 \
              ASR_HOTWORDS='小宇 宇树 宇树G1 具身智能 空间智能 机械臂 机器狗 机械狗 灵巧手 小车 1801 1814 前进 后退 向前 向后 左转 右转 转身 一米 两米 半米 握手 比心 挥手 停下' \
              PYTHONPATH='${ROOT}/services/brain_server' && \
       exec /opt/venvs/modular/bin/python -m uvicorn brain_server.speech_service:app --host 0.0.0.0 --port 8115 > '${LOG_DIR}/speech_service.log' 2>&1"

    echo "[g1_brain] Starting brain_server on :8100..."
    docker exec -d "${CONTAINER}" bash -lc \
      "cd '${ROOT}' && \
       export AGIBOT_PROJECT_ROOT='${ROOT}' \
              AGIBOT_TOUR_GUIDE_ROOT='${ROOT}' \
              BRAIN_BACKEND=local_omni \
              BRAIN_ALLOW_MOCK=0 \
              CONSOLE_URL='http://127.0.0.1:8090' \
              ROBOT_MCP_CONSOLE_URL='http://127.0.0.1:8090' \
              NO_PROXY='localhost,127.0.0.1,::1,192.168.1.0/24' \
              no_proxy='localhost,127.0.0.1,::1,192.168.1.0/24' \
              PYTHONPATH='${ROOT}/services:${ROOT}/ros2_ws/src/agibot_x2_hal:${ROOT}/ros2_ws/src/tour_guide_fsm:${ROOT}/services/brain_server' && \
       exec python3 -m uvicorn brain_server.app:app --host 0.0.0.0 --port 8100 > '${LOG_DIR}/brain_server.log' 2>&1"

    echo "[g1_brain] Waiting for :8110 (VLM), :8115 (ASR+TTS), and :8100 (brain_server)..."
    for _ in $(seq 1 90); do
      if python3 -c "
import urllib.request, json
op = urllib.request.build_opener(urllib.request.ProxyHandler({}))
h1 = json.loads(op.open('http://127.0.0.1:8110/health', timeout=2).read().decode())
assert h1.get('status', 'ok') == 'ok', h1
h2 = json.loads(op.open('http://127.0.0.1:8115/health', timeout=2).read().decode())
assert h2.get('asr_ready') and h2.get('tts_ready'), h2
h3 = json.loads(op.open('http://127.0.0.1:8100/health', timeout=2).read().decode())
assert h3.get('healthy'), h3
" >/dev/null 2>&1; then
        # Switch active profile to match loaded VLM
        curl --noproxy '*' -sf -X POST http://127.0.0.1:8100/v1/profile/switch \
          -H "Content-Type: application/json" \
          -d "{\"profile\":\"${PROFILE}\"}" >/dev/null 2>&1 || true
        echo "[g1_brain] READY! VLM=${vlm} (${PROFILE}) | :8110 VLM, :8115 ASR+TTS, :8100 Brain"
        nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader 2>/dev/null | sed 's/^/[g1_brain] VRAM: /' || true
        exit 0
      fi
      sleep 2
    done
    echo "[g1_brain] Startup timed out; tailing logs:" >&2
    tail -n 20 "${LOG_DIR}/llama_server.log" "${LOG_DIR}/speech_service.log" "${LOG_DIR}/brain_server.log" >&2 || true
    exit 1
    ;;
  stop)
    stop_brain_procs
    echo "[g1_brain] Stopped."
    nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader 2>/dev/null | sed 's/^/[g1_brain] VRAM: /' || true
    ;;
  status)
    docker ps --filter "name=^/${CONTAINER}$" --format 'container={{.Names}} status={{.Status}}'
    for pair in "8110/health:llama-server" "8115/health:speech_service" "8100/health:brain_server"; do
      ep="${pair%%:*}"; name="${pair##*:}"
      out=$(curl --noproxy '*' -sf "http://127.0.0.1:${ep}" 2>/dev/null || echo "DOWN")
      echo "[g1_brain] ${name} (:${ep%%/*}): ${out:0:180}"
    done
    nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader 2>/dev/null | sed 's/^/[g1_brain] VRAM: /' || true
    ;;
  logs)
    for f in llama_server.log speech_service.log brain_server.log; do
      echo "=== ${f} (last 20) ==="
      tail -n 20 "${LOG_DIR}/${f}" 2>/dev/null || true
    done
    ;;
  *)
    echo "Usage: $0 {start [qwen3_vl_8b|bonsai_27b|bonsai_27b_medium]|stop|status|logs}" >&2
    exit 1
    ;;
esac
