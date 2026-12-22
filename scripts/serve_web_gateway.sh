#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=lib/x2_common.sh
source "${SCRIPT_DIR}/lib/x2_common.sh"
PROJECT_DIR="$(x2_repo_root)"
LOG_DIR="${PROJECT_DIR}/logs"
mkdir -p "${LOG_DIR}"

ACTION="${1:-start}"
case "${ACTION}" in
  start|stop|restart|status) ;;
  -h|--help)
    echo "Usage: $0 [start|stop|restart|status]"
    echo "  Default port: GATEWAY_PORT=8090 (override with e.g. GATEWAY_PORT=8091)"
    exit 0
    ;;
  *)
    echo "[serve_web_gateway] Unknown action '${ACTION}'. Use start|stop|restart|status." >&2
    exit 2
    ;;
esac

export GATEWAY_HOST="${GATEWAY_HOST:-0.0.0.0}"
export GATEWAY_PORT="${GATEWAY_PORT:-8090}"
export BRAIN_SERVER_URL="${BRAIN_SERVER_URL:-http://127.0.0.1:8100}"
export SPEECH_SERVER_URL="${SPEECH_SERVER_URL:-${SPEECH_SERVICE_URL:-http://127.0.0.1:8115}}"
export SPEECH_SERVICE_URL="${SPEECH_SERVER_URL}"
export VISION_DETECTOR_URL="${VISION_DETECTOR_URL:-${X2_VISION_URL:-http://127.0.0.1:8120}}"
export ROBOT_CONSOLE_PORT="${ROBOT_CONSOLE_PORT:-8090}"
export CONSOLE_BRIDGE_MODE="${CONSOLE_BRIDGE_MODE:-standalone}"
export X2_ENABLE_SYNTHETIC_SLAM="${X2_ENABLE_SYNTHETIC_SLAM:-0}"
export WORKSTATION_IP="${WORKSTATION_IP:-$(x2_detect_workstation_ip)}"
export X2_AUDIO_WORKSTATION_IP="${X2_AUDIO_WORKSTATION_IP:-${WORKSTATION_IP}}"

PID_FILE="${LOG_DIR}/web_gateway.pid"
LOG_FILE="${LOG_DIR}/web_gateway.log"
CONTAINER_NAME="${GATEWAY_CONTAINER:-agibot_x2_tour_guide_humble}"

probe_port_identity() {
  local port="$1"
  python3 - "$port" <<'PY'
import json, socket, sys, urllib.request
port = int(sys.argv[1])
listening = False
for family, addr in ((socket.AF_INET, ("127.0.0.1", port)), (socket.AF_INET6, ("::1", port))):
    try:
        with socket.socket(family, socket.SOCK_STREAM) as s:
            s.settimeout(0.4)
            if s.connect_ex(addr) == 0:
                listening = True
                break
    except OSError:
        pass
if not listening:
    print("free")
    sys.exit(0)
try:
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with opener.open(f"http://127.0.0.1:{port}/api/gateway/info", timeout=1.5) as r:
        data = json.loads(r.read().decode("utf-8"))
    if data.get("gateway_mode") == "server_proxy" and data.get("service") == "agibot_web_gateway":
        print("our_gateway")
        sys.exit(0)
except Exception:
    pass
print("other_service")
PY
}

stop_owned_gateway() {
  if [[ -f "${PID_FILE}" ]]; then
    local old_pid
    old_pid="$(cat "${PID_FILE}" 2>/dev/null || true)"
    if [[ -n "${old_pid}" ]] && [[ "${old_pid}" != docker:* ]]; then
      if [[ "${old_pid}" =~ ^[0-9]+$ ]] && kill -0 "${old_pid}" 2>/dev/null; then
        local cmdline=""
        cmdline="$(tr '\0' ' ' < "/proc/${old_pid}/cmdline" 2>/dev/null || true)"
        if [[ "${cmdline}" == *"web_console.server_gateway"* ]]; then
          echo "[serve_web_gateway] Stopping owned host gateway pid=${old_pid}"
          kill -TERM "${old_pid}" 2>/dev/null || true
          for _ in $(seq 1 15); do
            kill -0 "${old_pid}" 2>/dev/null || break
            sleep 0.2
          done
          if kill -0 "${old_pid}" 2>/dev/null; then
            kill -KILL "${old_pid}" 2>/dev/null || true
            sleep 0.2
          fi
        else
          echo "[serve_web_gateway] Ignoring stale PID ${old_pid} (not web_console.server_gateway)."
        fi
      fi
    elif [[ "${old_pid}" == docker:* ]]; then
      local cname="${old_pid#docker:}"
      if [[ "${cname}" == "${CONTAINER_NAME}" ]] && command -v docker >/dev/null 2>&1; then
        if docker ps --filter "name=^/${cname}$" --format '{{.Names}}' | grep -qx "${cname}"; then
          docker exec "${cname}" pkill -TERM -f "[w]eb_console\.server_gateway" >/dev/null 2>&1 || true
          for _ in $(seq 1 15); do
            docker exec "${cname}" pgrep -f "[w]eb_console\.server_gateway" >/dev/null 2>&1 || break
            sleep 0.2
          done
          docker exec "${cname}" pkill -KILL -f "[w]eb_console\.server_gateway" >/dev/null 2>&1 || true
        fi
      fi
    fi
    rm -f "${PID_FILE}"
  fi
  if command -v docker >/dev/null 2>&1 && docker ps --filter "name=^/${CONTAINER_NAME}$" --format '{{.Names}}' | grep -qx "${CONTAINER_NAME}"; then
    docker exec "${CONTAINER_NAME}" pkill -TERM -f "[w]eb_console\.server_gateway" >/dev/null 2>&1 || true
  fi
}

gateway_child_alive() {
  local mode="$1"
  local ref="$2"
  if [[ "${mode}" == "host" ]]; then
    kill -0 "${ref}" 2>/dev/null
  else
    docker exec "${ref}" pgrep -f "[w]eb_console\.server_gateway" >/dev/null 2>&1
  fi
}

if [[ "${ACTION}" == "stop" ]]; then
  stop_owned_gateway
  echo "[serve_web_gateway] Stopped."
  exit 0
fi

if [[ "${ACTION}" == "status" ]]; then
  ID="$(probe_port_identity "${GATEWAY_PORT}")"
  echo "[serve_web_gateway] port=${GATEWAY_PORT} status=${ID}"
  if [[ "${ID}" == "our_gateway" ]]; then
    curl -sf --max-time 2 "http://127.0.0.1:${GATEWAY_PORT}/api/gateway/info" && echo ""
    exit 0
  fi
  exit 1
fi

if [[ "${ACTION}" == "restart" ]]; then
  stop_owned_gateway
fi

PORT_STATE="$(probe_port_identity "${GATEWAY_PORT}")"
if [[ "${PORT_STATE}" == "our_gateway" ]]; then
  echo "[serve_web_gateway] Already running & verified on http://${GATEWAY_HOST}:${GATEWAY_PORT} (idempotent)."
  exit 0
elif [[ "${PORT_STATE}" == "other_service" ]]; then
  echo "[serve_web_gateway] ERROR: Port ${GATEWAY_PORT} is already in use by another process (NOT agibot_web_gateway)." >&2
  echo "[serve_web_gateway] Refusing to terminate unrelated processes. Free port ${GATEWAY_PORT} or retry with GATEWAY_PORT=8091 $0 start" >&2
  exit 1
fi

if command -v docker >/dev/null 2>&1; then
  if ! python3 -c "import flask, requests" >/dev/null 2>&1; then
    if ! docker ps --filter "name=^/${CONTAINER_NAME}$" --format '{{.Names}}' | grep -qx "${CONTAINER_NAME}" && [[ -f "${PROJECT_DIR}/docker-compose.yml" ]]; then
      echo "[serve_web_gateway] Starting project ROS/Console container ${CONTAINER_NAME}..."
      docker compose -f "${PROJECT_DIR}/docker-compose.yml" up -d --no-deps "${CONTAINER_NAME}" >/dev/null
    fi
  fi
fi

LAUNCH_MODE=""
LAUNCH_REF=""
ACTIVE_LOG="${LOG_FILE}"

if python3 -c "import flask, requests" >/dev/null 2>&1; then
  if touch "${LOG_FILE}" >/dev/null 2>&1 && [[ -w "${LOG_FILE}" ]]; then
    : > "${LOG_FILE}"
  else
    ACTIVE_LOG="/tmp/web_gateway.log"
    : > "${ACTIVE_LOG}"
  fi
  export AGIBOT_PROJECT_ROOT="${PROJECT_DIR}"
  export AGIBOT_TOUR_GUIDE_ROOT="${PROJECT_DIR}"
  export PYTHONPATH="${PROJECT_DIR}/services:${PROJECT_DIR}/services/web_console:${PROJECT_DIR}/ros2_ws/src/agibot_x2_hal:${PROJECT_DIR}/ros2_ws/src/tour_guide_fsm:${PROJECT_DIR}/ros2_ws/src/tour_guide_bringup:${PYTHONPATH:-}"
  setsid python3 -u -m web_console.server_gateway > "${ACTIVE_LOG}" 2>&1 < /dev/null &
  GW_PID=$!
  echo "${GW_PID}" > "${PID_FILE}"
  LAUNCH_MODE="host"
  LAUNCH_REF="${GW_PID}"
elif command -v docker >/dev/null 2>&1 && docker ps --filter "name=^/${CONTAINER_NAME}$" --format '{{.Names}}' | grep -qx "${CONTAINER_NAME}"; then
  if docker exec "${CONTAINER_NAME}" sh -c ": > '${LOG_FILE}'" >/dev/null 2>&1; then
    ACTIVE_LOG="${LOG_FILE}"
  else
    ACTIVE_LOG="/tmp/web_gateway.log"
  fi
  docker exec -d "${CONTAINER_NAME}" bash -lc "
    source /opt/ros/humble/setup.bash &&
    export AGIBOT_PROJECT_ROOT='${PROJECT_DIR}' AGIBOT_TOUR_GUIDE_ROOT='${PROJECT_DIR}' \
           GATEWAY_HOST='${GATEWAY_HOST}' GATEWAY_PORT='${GATEWAY_PORT}' \
           BRAIN_SERVER_URL='${BRAIN_SERVER_URL}' SPEECH_SERVER_URL='${SPEECH_SERVER_URL}' SPEECH_SERVICE_URL='${SPEECH_SERVER_URL}' \
           VISION_DETECTOR_URL='${VISION_DETECTOR_URL}' \
           WORKSTATION_IP='${WORKSTATION_IP}' X2_AUDIO_WORKSTATION_IP='${X2_AUDIO_WORKSTATION_IP}' \
           ROBOT_CONSOLE_PORT='${ROBOT_CONSOLE_PORT}' ROBOT_CONSOLE_URL='${ROBOT_CONSOLE_URL:-}' \
           CONSOLE_BRIDGE_MODE='standalone' X2_ENABLE_SYNTHETIC_SLAM='${X2_ENABLE_SYNTHETIC_SLAM}' \
           PYTHONPATH='${PROJECT_DIR}/services:${PROJECT_DIR}/services/web_console:${PROJECT_DIR}/ros2_ws/src/agibot_x2_hal:${PROJECT_DIR}/ros2_ws/src/tour_guide_fsm:${PROJECT_DIR}/ros2_ws/src/tour_guide_bringup:\${PYTHONPATH:-}' &&
    cd '${PROJECT_DIR}' &&
    exec python3 -u -m web_console.server_gateway > '${ACTIVE_LOG}' 2>&1
  "
  echo "docker:${CONTAINER_NAME}" > "${PID_FILE}"
  LAUNCH_MODE="docker"
  LAUNCH_REF="${CONTAINER_NAME}"
else
  echo "[serve_web_gateway] ERROR: neither host python3 has flask+requests nor container ${CONTAINER_NAME} is running." >&2
  exit 1
fi

sleep 0.3
for _ in $(seq 1 45); do
  if ! gateway_child_alive "${LAUNCH_MODE}" "${LAUNCH_REF}"; then
    echo "[serve_web_gateway] ERROR: Gateway process exited immediately after launch. Log tail (${ACTIVE_LOG}):" >&2
    if [[ "${LAUNCH_MODE}" == "docker" && "${ACTIVE_LOG}" == "/tmp/web_gateway.log" ]]; then
      docker exec "${CONTAINER_NAME}" tail -n 30 "${ACTIVE_LOG}" >&2 || true
    else
      tail -n 30 "${ACTIVE_LOG}" >&2 || true
    fi
    rm -f "${PID_FILE}"
    exit 1
  fi
  if [[ "$(probe_port_identity "${GATEWAY_PORT}")" == "our_gateway" ]]; then
    echo "[serve_web_gateway] Verified & listening on http://${GATEWAY_HOST}:${GATEWAY_PORT} (mode=${LAUNCH_MODE}, ref=${LAUNCH_REF})"
    exit 0
  fi
  sleep 0.3
done

echo "[serve_web_gateway] ERROR: Timed out waiting for verified gateway on :${GATEWAY_PORT}. Log tail (${ACTIVE_LOG}):" >&2
if [[ "${LAUNCH_MODE}" == "docker" && "${ACTIVE_LOG}" == "/tmp/web_gateway.log" ]]; then
  docker exec "${CONTAINER_NAME}" tail -n 30 "${ACTIVE_LOG}" >&2 || true
else
  tail -n 30 "${ACTIVE_LOG}" >&2 || true
fi
stop_owned_gateway
exit 1
