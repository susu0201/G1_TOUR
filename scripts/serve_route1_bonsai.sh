#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=lib/x2_common.sh
source "${SCRIPT_DIR}/lib/x2_common.sh"
PROJECT_DIR="$(x2_repo_root)"
LOG_DIR="${PROJECT_DIR}/logs/route1"
mkdir -p "${LOG_DIR}"

MODE="nothink"
while [[ $# -gt 0 ]]; do
  case "$1" in
    --mode)
      MODE="${2:-nothink}"
      shift 2
      ;;
    *)
      echo "Usage: $0 [--mode medium|nothink]" >&2
      exit 1
      ;;
  esac
done

PROFILE="modular_bonsai_27b_${MODE}"
if [[ "${MODE}" != "medium" && "${MODE}" != "nothink" ]]; then
  echo "Invalid mode: ${MODE}. Must be medium or nothink." >&2
  exit 1
fi

echo "[Route 1] Stopping any prior Route 1 processes in tour_guide_brain..."
docker exec tour_guide_brain bash -lc \
  "pkill -f '[l]lama-server' 2>/dev/null || true; \
   pkill -f '[b]rain_server.speech_service' 2>/dev/null || true; \
   pkill -f '[u]vicorn brain_server.app' 2>/dev/null || true"
sleep 2

MODEL_GGUF="${PROJECT_DIR}/models/bonsai_27b/Ternary-Bonsai-2.5-27B-Q2_0.gguf"
MMPROJ_GGUF="${PROJECT_DIR}/models/bonsai_27b/Ternary-Bonsai-2.5-27B-mmproj-Q8_0.gguf"

EXTRA_LLAMA_ARGS=""
if [[ "${MODE}" == "nothink" ]]; then
  EXTRA_LLAMA_ARGS="--reasoning off --reasoning-budget 0"
else
  EXTRA_LLAMA_ARGS="--reasoning on --reasoning-effort medium"
fi

echo "[Route 1] Starting llama-server (${MODE}) on :8110..."
docker exec -d tour_guide_brain bash -lc \
  "exec llama-server \
    -m ${MODEL_GGUF} \
    --mmproj ${MMPROJ_GGUF} \
    -ngl 99 -fa on -c 8192 -np 1 --jinja --min-p 0 \
    ${EXTRA_LLAMA_ARGS} \
    --host 0.0.0.0 --port 8110 > ${LOG_DIR}/llama_server_${MODE}.log 2>&1"

ASR_ENGINE_VAL="${ASR_ENGINE:-sensevoice}"
echo "[Route 1] Starting ASR (${ASR_ENGINE_VAL}) + CosyVoice2 speech_service on :8115..."
docker exec -d tour_guide_brain bash -lc \
  "cd ${PROJECT_DIR} && \
   ASR_ENGINE=${ASR_ENGINE_VAL} \
   PYTHONPATH=${PROJECT_DIR}/services/brain_server \
   exec /opt/venvs/modular/bin/python -m uvicorn brain_server.speech_service:app --host 0.0.0.0 --port 8115 > ${LOG_DIR}/speech_service.log 2>&1"

if [[ "${ENABLE_VISION_DETECTOR:-1}" == "1" ]]; then
  echo "[Route 1] Starting YOLOE-26s perception microservice on :8120..."
  if ! "${PROJECT_DIR}/scripts/serve_vision_detector.sh"; then
    echo "[Route 1] WARN: vision_detector (:8120) failed to start; continuing without open-vocab detector." >&2
  fi
fi

echo "[Route 1] Starting brain_server on :8100 (live strict health mode)..."
docker exec -d tour_guide_brain bash -lc \
  "cd ${PROJECT_DIR} && \
   BRAIN_BACKEND=local_omni \
   BRAIN_ALLOW_MOCK=0 \
   PYTHONPATH=${PROJECT_DIR}/services:${PROJECT_DIR}/ros2_ws/src/agibot_x2_hal:${PROJECT_DIR}/ros2_ws/src/tour_guide_fsm:${PROJECT_DIR}/services/brain_server \
   exec python3 -m uvicorn brain_server.app:app --host 0.0.0.0 --port 8100 > ${LOG_DIR}/brain_server.log 2>&1"

echo "[Route 1] Waiting for llama-server (:8110), speech_service (:8115), and brain_server (:8100)..."
for i in $(seq 1 90); do
  if python3 -c "
import urllib.request, json
opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
h_llama = json.loads(opener.open('http://127.0.0.1:8110/health', timeout=2).read().decode())
assert h_llama.get('status', 'ok') == 'ok', h_llama
h_sp = json.loads(opener.open('http://127.0.0.1:8115/health', timeout=2).read().decode())
assert h_sp.get('asr_ready') and h_sp.get('tts_ready'), h_sp
h_br = json.loads(opener.open('http://127.0.0.1:8100/health', timeout=2).read().decode())
assert h_br.get('healthy') and h_br.get('mode') == 'live_gpu_inference', h_br
" >/dev/null 2>&1; then
    python3 -c "
import urllib.request, json
opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
req = urllib.request.Request(
    'http://127.0.0.1:8100/v1/profile/switch',
    data=json.dumps({'profile': '${PROFILE}'}).encode(),
    headers={'Content-Type': 'application/json'},
    method='POST'
)
print(opener.open(req, timeout=5).read().decode())
comp_req = urllib.request.Request(
    'http://127.0.0.1:8110/v1/chat/completions',
    data=json.dumps({'messages': [{'role': 'user', 'content': '你好'}], 'max_tokens': 8, 'temperature': 0.0}).encode(),
    headers={'Content-Type': 'application/json'},
    method='POST'
)
comp = json.loads(opener.open(comp_req, timeout=20).read().decode())
assert comp.get('choices'), comp
h_br = json.loads(opener.open('http://127.0.0.1:8100/health', timeout=3).read().decode())
assert h_br.get('healthy') and h_br.get('mode') == 'live_gpu_inference' and h_br.get('active_profile') == '${PROFILE}', h_br
print('[Route 1] Verified live CUDA inference:', json.dumps({'active_profile': h_br.get('active_profile'), 'service_status': h_br.get('service_status'), 'loaded_model': h_br.get('loaded_model')}, ensure_ascii=False))
"
    echo "[Route 1] Ready! Profile=${PROFILE}"
    if [ "${ENABLE_WEB_GATEWAY:-1}" = "1" ] && [ -x "${PROJECT_DIR}/scripts/serve_web_gateway.sh" ]; then
      bash "${PROJECT_DIR}/scripts/serve_web_gateway.sh" start
    fi
    exit 0
  fi
  sleep 2
done

echo "[Route 1] Timed out waiting for services. Recent logs in ${LOG_DIR}:" >&2
tail -n 20 "${LOG_DIR}/llama_server_${MODE}.log" "${LOG_DIR}/speech_service.log" "${LOG_DIR}/brain_server.log" >&2 || true
exit 1
