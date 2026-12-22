#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=lib/x2_common.sh
source "${SCRIPT_DIR}/lib/x2_common.sh"
PROJECT_DIR="$(x2_repo_root)"
LOG_DIR="${PROJECT_DIR}/logs/mvp_stack"
SIM_ROOT="${LOG_DIR}/sim_workspace"
CONSOLE_PORT="${CONSOLE_PORT:-8090}"
BRAIN_PORT="${BRAIN_PORT:-8100}"
SIM_DOMAIN="${SIM_ROS_DOMAIN_ID:-29}"
KEEP_BRAIN=0
WS_IP="$(x2_detect_workstation_ip)"
mkdir -p "${LOG_DIR}"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --keep-brain)
      KEEP_BRAIN=1
      shift
      ;;
    *)
      echo "Usage: $0 [--keep-brain]" >&2
      exit 1
      ;;
  esac
done

# Always stop the standalone Web Gateway so Gateway and Mock Console never contend on CONSOLE_PORT.
if [[ -x "${PROJECT_DIR}/scripts/serve_web_gateway.sh" ]]; then
  bash "${PROJECT_DIR}/scripts/serve_web_gateway.sh" stop >/dev/null 2>&1 || true
fi

# Clean up any prior simulation processes strictly inside project containers.
if [[ "${KEEP_BRAIN}" -eq 0 ]]; then
  if docker ps --filter "name=^/tour_guide_brain$" --format '{{.Names}}' | grep -qx 'tour_guide_brain'; then
    docker exec tour_guide_brain bash -lc "pkill -f '[u]vicorn brain_server.app:app' 2>/dev/null || true"
  fi
fi

if docker ps --filter "name=^/agibot_x2_tour_guide_humble$" --format '{{.Names}}' | grep -qx 'agibot_x2_tour_guide_humble'; then
  docker exec agibot_x2_tour_guide_humble bash -lc \
    "pkill -f '[t]our_guide_bringup' 2>/dev/null || true; \
     pkill -f '[t]our_guide_fsm_node' 2>/dev/null || true; \
     pkill -f '[w]eb_console.server_gateway' 2>/dev/null || true; \
     pkill -f '[w]eb_console.flask_app' 2>/dev/null || true"
fi

sleep 0.5

# Refuse to silently clobber any unrelated listener holding CONSOLE_PORT.
if python3 - "${CONSOLE_PORT}" <<'PY'
import socket, sys
port = int(sys.argv[1])
for fam, addr in ((socket.AF_INET, ("127.0.0.1", port)), (socket.AF_INET6, ("::1", port))):
    try:
        with socket.socket(fam, socket.SOCK_STREAM) as s:
            s.settimeout(0.3)
            if s.connect_ex(addr) == 0:
                sys.exit(0)
    except OSError:
        pass
sys.exit(1)
PY
then
  echo "[start_mvp_stack] ERROR: Port ${CONSOLE_PORT} is already in use by another process. Refusing to clobber unrelated services; free port ${CONSOLE_PORT} or pass CONSOLE_PORT=8091." >&2
  exit 1
fi

# Ensure both project containers are running via project-scoped docker compose.
for svc_pair in "tour_guide_brain:brain" "agibot_x2_tour_guide_humble:ros"; do
  cname="${svc_pair%%:*}"
  svc="${svc_pair##*:}"
  if ! docker ps --filter "name=^/${cname}$" --format '{{.Names}}' | grep -qx "${cname}"; then
    docker compose -f "${PROJECT_DIR}/docker-compose.yml" up -d --no-deps "${svc}" >/dev/null
  fi
done

# Stage isolated synthetic simulation workspace (never writes config/scenes/floor_18f/ or data/knowledge_base/).
docker exec agibot_x2_tour_guide_humble rm -rf "${SIM_ROOT}" >/dev/null 2>&1 || true
rm -rf "${SIM_ROOT}"
mkdir -p "${SIM_ROOT}/config/scenes/sim_18f" "${SIM_ROOT}/data/knowledge_base/raw" "${SIM_ROOT}/data/knowledge_base/parsed" "${SIM_ROOT}/data/knowledge_base/scene_sync" "${SIM_ROOT}/logs"
cp "${PROJECT_DIR}/tests/fixtures/sample_scene_graph.yaml" "${SIM_ROOT}/config/floor_scene_graph.yaml"
cp "${PROJECT_DIR}/tests/fixtures/sample_scene_graph.yaml" "${SIM_ROOT}/config/scenes/sim_18f/scene.yaml"
cat > "${SIM_ROOT}/config/active_scene.yaml" <<'YAML'
active_scene_id: sim_18f
updated_ts: 0.0
YAML
for cfg in brain_backends.yaml robot_actions.yaml system_prompt_config.yaml tts_pronunciation.yaml object_lexicon.json; do
  if [[ -f "${PROJECT_DIR}/config/${cfg}" ]]; then
    cp "${PROJECT_DIR}/config/${cfg}" "${SIM_ROOT}/config/${cfg}"
  fi
done
if [[ -f "${PROJECT_DIR}/tests/fixtures/sample_lab_devices.md" ]]; then
  cp "${PROJECT_DIR}/tests/fixtures/sample_lab_devices.md" "${SIM_ROOT}/data/knowledge_base/raw/sim_lab_devices.md"
  PYTHONPYCACHEPREFIX=/tmp/x2_pycache python3 "${PROJECT_DIR}/data/knowledge_base/ingest.py" \
    --raw-dir "${SIM_ROOT}/data/knowledge_base/raw" \
    --out-dir "${SIM_ROOT}/data/knowledge_base/parsed" >/dev/null
fi

ALLOW_MOCK_FLAG="1"
if NO_PROXY=127.0.0.1,localhost python3 -c "import urllib.request; opener=urllib.request.build_opener(urllib.request.ProxyHandler({})); r=opener.open('http://127.0.0.1:8110/health', timeout=1.5); assert r.status == 200" >/dev/null 2>&1; then
  ALLOW_MOCK_FLAG="0"
fi
echo "[start_mvp_stack] Staging isolated sim (ROS_DOMAIN_ID=${SIM_DOMAIN}, lo-only CycloneDDS, ENABLE_LOCOMOTION=false, ENABLE_GESTURES=false, BRAIN_ALLOW_MOCK=${ALLOW_MOCK_FLAG})"

# 1. Start brain_server inside tour_guide_brain (unless --keep-brain already has it healthy)
if [[ "${KEEP_BRAIN}" -eq 0 ]] || ! NO_PROXY=127.0.0.1,localhost python3 -c "import urllib.request; opener=urllib.request.build_opener(urllib.request.ProxyHandler({})); opener.open('http://127.0.0.1:${BRAIN_PORT}/health', timeout=1.5)" >/dev/null 2>&1; then
  docker exec -d tour_guide_brain bash -lc \
    "cd '${PROJECT_DIR}' && \
     export AGIBOT_PROJECT_ROOT='${SIM_ROOT}' AGIBOT_TOUR_GUIDE_ROOT='${SIM_ROOT}' \
            BRAIN_BACKEND=local_omni BRAIN_ALLOW_MOCK='${ALLOW_MOCK_FLAG}' \
            NO_PROXY='localhost,127.0.0.1,::1' no_proxy='localhost,127.0.0.1,::1' \
            PYTHONPATH='${PROJECT_DIR}/services:${PROJECT_DIR}/ros2_ws/src/agibot_x2_hal:${PROJECT_DIR}/ros2_ws/src/tour_guide_fsm:${PROJECT_DIR}/services/brain_server' && \
     exec python3 -m uvicorn brain_server.app:app --host 0.0.0.0 --port ${BRAIN_PORT} > '${LOG_DIR}/brain_server.log' 2>&1"
fi

# 2. Start isolated mock_mvp.launch.py inside agibot_x2_tour_guide_humble (loopback DDS, separate domain)
docker exec -d agibot_x2_tour_guide_humble bash -lc \
  "set +u && source /opt/ros/humble/setup.bash && \
   source '${PROJECT_DIR}/ros2_ws/install/setup.bash' && set -u && \
   export AGIBOT_PROJECT_ROOT='${SIM_ROOT}' AGIBOT_TOUR_GUIDE_ROOT='${SIM_ROOT}' \
          RMW_IMPLEMENTATION=rmw_cyclonedds_cpp \
          CYCLONEDDS_URI='file://${PROJECT_DIR}/config/cyclonedds.xml' \
          ROS_DOMAIN_ID='${SIM_DOMAIN}' \
          ENABLE_LOCOMOTION=false ENABLE_GESTURES=false \
          NO_PROXY='localhost,127.0.0.1,::1' no_proxy='localhost,127.0.0.1,::1' && \
   exec ros2 launch tour_guide_bringup mock_mvp.launch.py \
     hal_mode:=mock \
     scene_graph_path:='${SIM_ROOT}/config/floor_scene_graph.yaml' > '${LOG_DIR}/ros2_mvp.log' 2>&1"

# 3. Start unified Flask web_console in isolated local ros2 simulation mode
docker exec -d agibot_x2_tour_guide_humble bash -lc \
  "set +u && source /opt/ros/humble/setup.bash && \
   source '${PROJECT_DIR}/ros2_ws/install/setup.bash' && set -u && \
   cd '${PROJECT_DIR}' && \
   export AGIBOT_PROJECT_ROOT='${SIM_ROOT}' AGIBOT_TOUR_GUIDE_ROOT='${SIM_ROOT}' \
          RMW_IMPLEMENTATION=rmw_cyclonedds_cpp \
          CYCLONEDDS_URI='file://${PROJECT_DIR}/config/cyclonedds.xml' \
          ROS_DOMAIN_ID='${SIM_DOMAIN}' \
          ENABLE_LOCOMOTION=false ENABLE_GESTURES=false \
          X2_SIM_MODE=1 ROBOT_CONSOLE_URL='' \
          CONSOLE_BRIDGE_MODE=ros2 BRAIN_SERVER_URL='http://127.0.0.1:${BRAIN_PORT}' \
          WORKSTATION_IP='${WS_IP}' X2_AUDIO_WORKSTATION_IP='${WS_IP}' \
          WEB_CONSOLE_HOST=0.0.0.0 WEB_CONSOLE_PORT='${CONSOLE_PORT}' \
          NO_PROXY='localhost,127.0.0.1,::1' no_proxy='localhost,127.0.0.1,::1' && \
   export PYTHONPATH='${PROJECT_DIR}/services:${PROJECT_DIR}/ros2_ws/src/agibot_x2_hal:${PROJECT_DIR}/ros2_ws/src/tour_guide_fsm:${PROJECT_DIR}/ros2_ws/src/tour_guide_bringup:${PROJECT_DIR}/services/web_console:'\"\${PYTHONPATH:-}\" && \
   exec python3 -u -m web_console.flask_app > '${LOG_DIR}/web_console.log' 2>&1"

echo "Waiting for Brain Server (:${BRAIN_PORT}) and Isolated Mock Console (:${CONSOLE_PORT})..."
for i in $(seq 1 40); do
  if python3 - "${BRAIN_PORT}" "${CONSOLE_PORT}" <<'PY' >/dev/null 2>&1
import json, sys, urllib.request
bp, cp = int(sys.argv[1]), int(sys.argv[2])
opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
bh = json.loads(opener.open(f"http://127.0.0.1:{bp}/health", timeout=1.5).read().decode())
gw = json.loads(opener.open(f"http://127.0.0.1:{cp}/api/gateway/info", timeout=1.5).read().decode())
st = json.loads(opener.open(f"http://127.0.0.1:{cp}/api/status?probe_brain=true", timeout=2.0).read().decode())
assert bh.get("mode") is not None
assert gw.get("gateway_mode") == "direct_console", gw
assert st.get("bridge_mode") == "ros2", st
assert st.get("is_real_robot") is False, st
assert st.get("state") not in ("", "CONNECTING"), st
PY
  then
    echo "MVP isolated simulation stack UP!"
    echo "  Web Rescue Console: http://127.0.0.1:${CONSOLE_PORT} (LAN: http://${WS_IP}:${CONSOLE_PORT})"
    echo "  Brain Server      : http://127.0.0.1:${BRAIN_PORT}/health (ALLOW_MOCK=${ALLOW_MOCK_FLAG})"
    echo "  Isolated Root     : ${SIM_ROOT} (ROS_DOMAIN_ID=${SIM_DOMAIN}, lo-only CycloneDDS)"
    echo "  Logs              : ${LOG_DIR}"
    exit 0
  fi
  sleep 1
done

echo "MVP stack failed to respond safely within 40s. Recent logs:" >&2
tail -n 25 "${LOG_DIR}/brain_server.log" "${LOG_DIR}/ros2_mvp.log" "${LOG_DIR}/web_console.log" >&2 || true
exit 1
