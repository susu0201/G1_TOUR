#!/usr/bin/env bash
# Unified launcher for Unitree G1 Tour Guide Console + ROS 2 Humble Nav2 Stack on 5090.
# Usage:
#   ./scripts/g1_console.sh start [sim|live|gateway|standalone]
#   ./scripts/g1_console.sh stop
#   ./scripts/g1_console.sh status
#   ./scripts/g1_console.sh logs
set -euo pipefail

ROOT="/home/swf/ROBOT/g1_tour_guide"
CONTAINER="g1_tour_guide_humble"
PORT="${CONSOLE_PORT:-8090}"
PC2_HOST="${PC2_HOST:-192.168.1.50}"
CONSOLE_LOG="${ROOT}/logs/g1_console.log"
NAV_LOG="${ROOT}/logs/g1_nav_stack.log"
mkdir -p "${ROOT}/logs"

cmd="${1:-status}"
mode="${2:-sim}"

ensure_container() {
  if ! docker ps --filter "name=^/${CONTAINER}$" --format '{{.Names}}' | grep -qx "${CONTAINER}"; then
    if docker ps -a --filter "name=^/${CONTAINER}$" --format '{{.Names}}' | grep -qx "${CONTAINER}"; then
      docker start "${CONTAINER}" >/dev/null
    else
      docker run -d \
        --name "${CONTAINER}" \
        --network host \
        --shm-size 4g \
        --gpus all \
        -e RMW_IMPLEMENTATION=rmw_cyclonedds_cpp \
        -e CYCLONEDDS_URI="file://${ROOT}/config/cyclonedds.xml" \
        -e ROS_DOMAIN_ID="${ROS_DOMAIN_ID:-21}" \
        -e DISPLAY="${DISPLAY:-:0}" \
        -e QT_X11_NO_MITSHM=1 \
        -e CONSOLE_PORT="${PORT}" \
        -e AGIBOT_PROJECT_ROOT="${ROOT}" \
        -e AGIBOT_TOUR_GUIDE_ROOT="${ROOT}" \
        -e ROBOT_TYPE=g1 \
        -e ENABLE_LOCOMOTION=false \
        -e ENABLE_GESTURES=false \
        -e TZ=Asia/Shanghai \
        -e NO_PROXY="localhost,127.0.0.1,::1,192.168.1.0/24,10.0.1.0/24" \
        -v "${ROOT}:${ROOT}" \
        -v "/home/swf/ROBOT/from_4090:/home/swf/ROBOT/from_4090:ro" \
        -v "/home/swf/ROBOT/g1_nav:/home/swf/ROBOT/g1_nav:ro" \
        -v "/home/swf/.ssh:/home/swf/.ssh:ro" \
        -v "/tmp/.X11-unix:/tmp/.X11-unix:rw" \
        -w "${ROOT}" \
        g1_tour_guide:humble-dev \
        sleep infinity >/dev/null
    fi
  fi
}

stop_processes() {
  if docker ps --filter "name=^/${CONTAINER}$" --format '{{.Names}}' | grep -qx "${CONTAINER}"; then
    docker exec "${CONTAINER}" bash -lc "
      pkill -f '[w]eb_console.flask_app' 2>/dev/null || true
      pkill -f '[w]eb_console.server_gateway' 2>/dev/null || true
      pkill -f '[g]1_nav_stack.launch.py' 2>/dev/null || true
      pkill -f '[g]1_as2_localizer' 2>/dev/null || true
      pkill -f '[g]1_cmd_vel_bridge' 2>/dev/null || true
      pkill -f '[g]1_tour_bridge' 2>/dev/null || true
      pkill -f '[g]1_sensor_bridge' 2>/dev/null || true
      pkill -f '[f]ast_lio_g1.launch.py' 2>/dev/null || true
      pkill -f '[f]astlio_mapping' 2>/dev/null || true
      pkill -f '[n]av2_' 2>/dev/null || true
      pkill -f '[c]omponent_container' 2>/dev/null || true
      pkill -f '[m]ap_server' 2>/dev/null || true
      pkill -f '[l]ifecycle_manager' 2>/dev/null || true
      pkill -f '[b]t_navigator' 2>/dev/null || true
      pkill -f '[c]ontroller_server' 2>/dev/null || true
      pkill -f '[p]lanner_server' 2>/dev/null || true
      pkill -f '[b]ehavior_server' 2>/dev/null || true
      pkill -f '[v]elocity_smoother' 2>/dev/null || true
      pkill -f '[s]moother_server' 2>/dev/null || true
      pkill -f '[w]aypoint_follower' 2>/dev/null || true
    " || true
  fi
}

case "${cmd}" in
  start)
    ensure_container
    stop_processes
    sleep 1.0
    rm -f "${ROOT}/logs/nav2_health.json"

    bridge_mode="ros2"
    if [ "${mode}" = "gateway" ]; then
      echo "[g1_console] Starting 5090 Web Gateway -> PC2 onboard console (http://${PC2_HOST}:8090)..."
      docker exec -d "${CONTAINER}" bash -lc \
        "source /opt/ros/humble/setup.bash && \
         cd '${ROOT}' && \
         export AGIBOT_PROJECT_ROOT='${ROOT}' \
                AGIBOT_TOUR_GUIDE_ROOT='${ROOT}' \
                GATEWAY_HOST='0.0.0.0' \
                GATEWAY_PORT='${PORT}' \
                ROBOT_CONSOLE_URL='http://${PC2_HOST}:8090' \
                ROBOT_CONSOLE_PORT='8090' \
                BRAIN_SERVER_URL='http://127.0.0.1:8100' \
                SPEECH_SERVER_URL='http://127.0.0.1:8115' \
                SPEECH_SERVICE_URL='http://127.0.0.1:8115' \
                CONSOLE_BRIDGE_MODE='standalone' \
                ROBOT_TYPE='g1' \
                PYTHONPATH='${ROOT}/services:${ROOT}/services/web_console:${ROOT}/ros2_ws/src/agibot_x2_hal:${ROOT}/ros2_ws/src/tour_guide_fsm:${ROOT}/ros2_ws/src/tour_guide_bringup:'\"\${PYTHONPATH:-}\" && \
         exec python3 -u -m web_console.server_gateway > '${CONSOLE_LOG}' 2>&1"

      for _ in $(seq 1 30); do
        if curl --noproxy '*' -sf "http://127.0.0.1:${PORT}/api/gateway/info" >/dev/null 2>&1; then
          echo "[g1_console] Gateway READY: http://127.0.0.1:${PORT}/ -> PC2 http://${PC2_HOST}:8090"
          exit 0
        fi
        sleep 0.4
      done
      echo "[g1_console] Gateway startup timed out; tailing logs:" >&2
      tail -n 30 "${CONSOLE_LOG}" >&2 || true
      exit 1
    elif [ "${mode}" = "standalone" ]; then
      bridge_mode="standalone"
    else
      echo "[g1_console] Launching G1 Nav2 Stack (mode=${mode}, pc2=${PC2_HOST}, enable_locomotion=false)..."
      docker exec -d "${CONTAINER}" bash -lc \
        "source /opt/ros/humble/setup.bash && \
         source '${ROOT}/ros2_ws/install/setup.bash' && \
         export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp \
                CYCLONEDDS_URI='file://${ROOT}/config/cyclonedds.xml' && \
         exec ros2 launch g1_tour_bridge g1_nav_stack.launch.py \
           mode:='${mode}' \
           pc2_host:='${PC2_HOST}' \
           enable_locomotion_on_start:=false \
           > '${NAV_LOG}' 2>&1"
      # Wait for Nav2 lifecycle & g1_tour_bridge to come ready
      for _ in $(seq 1 40); do
        if [ -f "${ROOT}/logs/nav2_health.json" ] && grep -q '"ready": true' "${ROOT}/logs/nav2_health.json" 2>/dev/null; then
          echo "[g1_console] Nav2 + g1_tour_bridge READY (mode=${mode})."
          break
        fi
        sleep 0.5
      done
    fi

    echo "[g1_console] Starting Web Console (bridge_mode=${bridge_mode}, port=${PORT})..."
    docker exec -d "${CONTAINER}" bash -lc \
      "source /opt/ros/humble/setup.bash && \
       source '${ROOT}/ros2_ws/install/setup.bash' && \
       cd '${ROOT}' && \
       export AGIBOT_PROJECT_ROOT='${ROOT}' \
              AGIBOT_TOUR_GUIDE_ROOT='${ROOT}' \
              RMW_IMPLEMENTATION='rmw_cyclonedds_cpp' \
              CYCLONEDDS_URI='file://${ROOT}/config/cyclonedds.xml' \
              CONSOLE_PORT='${PORT}' \
              CONSOLE_BRIDGE_MODE='${bridge_mode}' \
              X2_NAV_BACKEND='nav2' \
              X2_WAKE_WORD='小宇' \
              X2_WAKE_WORD_REQUIRED="${X2_WAKE_WORD_REQUIRED:-true}" \
              X2_WAKE_WINDOW_S="${X2_WAKE_WINDOW_S:-0}" \
              X2_SPEAK_TEXT_REPLIES='1' \
              ROBOT_TYPE='g1' \
              ENABLE_LOCOMOTION=false \
              ENABLE_GESTURES=false \
              PYTHONPATH='${ROOT}/services:${ROOT}/services/web_console:${ROOT}/ros2_ws/src/agibot_x2_hal:${ROOT}/ros2_ws/src/tour_guide_fsm:'"\${PYTHONPATH:-}" && \
       exec python3 -u -m web_console.flask_app > '${CONSOLE_LOG}' 2>&1"

    for _ in $(seq 1 30); do
      if curl --noproxy '*' -sf "http://127.0.0.1:${PORT}/api/status" >/dev/null 2>&1; then
        echo "[g1_console] Ready: http://127.0.0.1:${PORT}/  (mode=${mode}, bridge=${bridge_mode})"
        exit 0
      fi
      sleep 0.4
    done
    echo "[g1_console] Startup timed out; tailing logs:" >&2
    tail -n 30 "${CONSOLE_LOG}" >&2 || true
    tail -n 30 "${NAV_LOG}" >&2 || true
    exit 1
    ;;
  stop)
    stop_processes
    echo "[g1_console] Stopped Console & G1 Nav2 Stack."
    ;;
  status)
    docker ps --filter "name=^/${CONTAINER}$" --format 'container={{.Names}} status={{.Status}}'
    if curl --noproxy '*' -sf "http://127.0.0.1:${PORT}/api/status" >/tmp/g1_st.json 2>/dev/null; then
      python3 -c '
import json
s = json.load(open("/tmp/g1_st.json"))
nh = s.get("nav2_health") or {}
print("[g1_console] UP http://127.0.0.1:'"${PORT}"'/ | bridge=%s | state=%s | nav2_ready=%s | loco=%s | estop=%s | pose=%s | block=%s" % (
    s.get("bridge_mode"), s.get("state"), nh.get("ready"), s.get("enable_locomotion"), s.get("estop"), s.get("robot_pose"), s.get("motion_block_reason")))
'
      rm -f /tmp/g1_st.json
    else
      echo "[g1_console] Console DOWN"
    fi
    ;;
  logs)
    echo "=== g1_nav_stack.log (last 30) ==="
    tail -n 30 "${NAV_LOG}" 2>/dev/null || true
    echo "=== g1_console.log (last 30) ==="
    tail -n 30 "${CONSOLE_LOG}" 2>/dev/null || true
    ;;
  *)
    echo "Usage: $0 {start [sim|live|standalone]|stop|status|logs}" >&2
    exit 1
    ;;
esac
