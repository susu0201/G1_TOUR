#!/usr/bin/env bash
set -euo pipefail

ROOT="/home/swf/ROBOT/g1_tour_guide"
CONTAINER="g1_tour_guide_humble"
PORT="${CONSOLE_PORT:-8090}"
LOG_FILE="${ROOT}/logs/g1_console.log"
mkdir -p "${ROOT}/logs"

cmd="${1:-status}"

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

case "${cmd}" in
  start)
    ensure_container
    docker exec "${CONTAINER}" bash -lc "pkill -f '[w]eb_console.flask_app' 2>/dev/null || true"
    sleep 0.5
    docker exec -d "${CONTAINER}" bash -lc \
      "source /opt/ros/humble/setup.bash && \
       cd '${ROOT}' && \
       export AGIBOT_PROJECT_ROOT='${ROOT}' \
              AGIBOT_TOUR_GUIDE_ROOT='${ROOT}' \
              CONSOLE_PORT='${PORT}' \
              ENABLE_LOCOMOTION=false \
              ENABLE_GESTURES=false \
              PYTHONPATH='${ROOT}/services:${ROOT}/services/web_console:${ROOT}/ros2_ws/src/agibot_x2_hal:${ROOT}/ros2_ws/src/tour_guide_fsm' && \
       exec python3 -u -m web_console.flask_app > '${LOG_FILE}' 2>&1"
    for _ in $(seq 1 25); do
      if NO_PROXY=127.0.0.1,localhost curl -sf "http://127.0.0.1:${PORT}/api/status" >/dev/null 2>&1; then
        echo "[g1_console] Ready: http://127.0.0.1:${PORT}/  (地图库在左侧 02 建图与地图 -> 顶部「地图库」)"
        exit 0
      fi
      sleep 0.4
    done
    echo "[g1_console] Startup timed out; tailing log:" >&2
    tail -n 30 "${LOG_FILE}" >&2 || true
    exit 1
    ;;
  stop)
    if docker ps --filter "name=^/${CONTAINER}$" --format '{{.Names}}' | grep -qx "${CONTAINER}"; then
      docker exec "${CONTAINER}" bash -lc "pkill -f '[w]eb_console.flask_app' 2>/dev/null || true"
    fi
    echo "[g1_console] Stopped."
    ;;
  status)
    docker ps --filter "name=^/${CONTAINER}$" --format 'container={{.Names}} status={{.Status}}'
    if NO_PROXY=127.0.0.1,localhost curl -sf "http://127.0.0.1:${PORT}/api/status" >/dev/null 2>&1; then
      echo "[g1_console] Console UP at http://127.0.0.1:${PORT}/"
    else
      echo "[g1_console] Console DOWN"
    fi
    ;;
  *)
    echo "Usage: $0 {start|stop|status}" >&2
    exit 1
    ;;
esac
