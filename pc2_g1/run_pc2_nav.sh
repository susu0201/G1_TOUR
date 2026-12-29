#!/usr/bin/env bash
# Onboard PC2 Manager for Unitree G1 ARM64 ROS 2 Humble Navigation Stack + Onboard Console.
# Runs ON PC2 (192.168.1.50).
#
# Usage:
#   ./pc2_g1/run_pc2_nav.sh build-image   # Build ARM64 ROS 2 Humble Nav2 Docker image on PC2
#   ./pc2_g1/run_pc2_nav.sh build-ws      # Compile aarch64 AS2 tracker + ROS 2 packages in container
#   ./pc2_g1/run_pc2_nav.sh start         # Start PC2 host hardware bridges + onboard Nav2/Console (locomotion LOCKED)
#   ./pc2_g1/run_pc2_nav.sh stop          # Stop onboard Nav2/Console container processes
#   ./pc2_g1/run_pc2_nav.sh stop-all      # Stop onboard Nav2/Console AND host hardware bridges
#   ./pc2_g1/run_pc2_nav.sh status        # Inspect container, localization, Nav2 & host bridge health
#   ./pc2_g1/run_pc2_nav.sh logs          # Tail onboard Nav2 & Console logs
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
IMAGE="${PC2_NAV_IMAGE:-g1_tour_pc2:humble-nav}"
CONTAINER="${PC2_NAV_CONTAINER:-g1_pc2_nav_humble}"
WORKSTATION_IP="${WORKSTATION_IP:-192.168.1.107}"
ROBOT_IP="${ROBOT_IP:-192.168.1.50}"
PORT="${CONSOLE_PORT:-8090}"
NAV_LOG="${ROOT}/logs/pc2_nav_stack.log"
CONSOLE_LOG="${ROOT}/logs/pc2_console.log"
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
        --shm-size 2g \
        -e RMW_IMPLEMENTATION=rmw_cyclonedds_cpp \
        -e CYCLONEDDS_URI="file://${ROOT}/config/cyclonedds.xml" \
        -e ROS_DOMAIN_ID="${ROS_DOMAIN_ID:-21}" \
        -e OPENBLAS_NUM_THREADS=1 \
        -e OMP_NUM_THREADS=1 \
        -e AGIBOT_PROJECT_ROOT="${ROOT}" \
        -e AGIBOT_TOUR_GUIDE_ROOT="${ROOT}" \
        -e ROBOT_TYPE=g1 \
        -e PC2_HOST=127.0.0.1 \
        -e PC2_MEDIA_URL="http://127.0.0.1:19522" \
        -e BRAIN_SERVER_URL="http://${WORKSTATION_IP}:8100" \
        -e WORKSTATION_IP="${WORKSTATION_IP}" \
        -e X2_AUDIO_WORKSTATION_IP="${X2_AUDIO_WORKSTATION_IP:-${WORKSTATION_IP}}" \
        -e ROBOT_IP="${ROBOT_IP}" \
        -e CONSOLE_PORT="${PORT}" \
        -e ENABLE_LOCOMOTION=false \
        -e ENABLE_GESTURES=false \
        -e TZ=Asia/Shanghai \
        -e NO_PROXY="localhost,127.0.0.1,::1,192.168.1.0/24,192.168.123.0/24" \
        -v "${ROOT}:${ROOT}" \
        -w "${ROOT}" \
        "${IMAGE}" \
        sleep infinity >/dev/null
    fi
  fi
}

build_image() {
  echo "[pc2_nav] Building ARM64 Docker image ${IMAGE} ..."
  docker build \
    --network host \
    -f "${ROOT}/docker/Dockerfile.g1.pc2.nav" \
    --build-arg USER_NAME="$(id -un)" \
    --build-arg USER_UID="$(id -u)" \
    --build-arg USER_GID="$(id -g)" \
    -t "${IMAGE}" \
    "${ROOT}/docker"
  echo "[pc2_nav] Image built: ${IMAGE}"
}

build_ws() {
  ensure_container
  echo "[pc2_nav] Compiling native aarch64 AS2 tracker inside ${CONTAINER} ..."
  docker exec "${CONTAINER}" bash -lc "
    set -eo pipefail
    g++ -O3 -std=c++17 '${ROOT}/pc2_g1/as2/tracker.cpp' \
      -I/usr/include/eigen3 \
      \$(pkg-config --cflags --libs opencv4) \
      -o '${ROOT}/pc2_g1/as2/tracker.new'
    mv '${ROOT}/pc2_g1/as2/tracker.new' '${ROOT}/pc2_g1/as2/tracker'
    ls -lh '${ROOT}/pc2_g1/as2/tracker'
  "
  echo "[pc2_nav] Building ROS 2 workspace inside ${CONTAINER} ..."
  docker exec "${CONTAINER}" bash -lc "
    set -eo pipefail
    source /opt/ros/humble/setup.bash
    cd '${ROOT}/ros2_ws'
    PKGS='agibot_x2_interfaces agibot_x2_hal tour_guide_fsm tour_guide_bringup g1_tour_bridge'
    if [ -d '${ROOT}/ros2_ws/src/fast_lio' ]; then
      PKGS=\"\${PKGS} fast_lio\"
    fi
    colcon build --packages-select \${PKGS} --symlink-install --cmake-args -DCMAKE_BUILD_TYPE=Release
  "
  echo "[pc2_nav] Build complete."
}

stop_nav_procs() {
  if docker ps --filter "name=^/${CONTAINER}$" --format '{{.Names}}' | grep -qx "${CONTAINER}"; then
    docker exec "${CONTAINER}" bash -lc "
      pkill -f '[w]eb_console.flask_app' 2>/dev/null || true
      pkill -f '[g]1_nav_stack.launch.py' 2>/dev/null || true
      pkill -f '[g]1_as2_localizer' 2>/dev/null || true
      pkill -f '[g]1_cmd_vel_bridge' 2>/dev/null || true
      pkill -f '[g]1_tour_bridge' 2>/dev/null || true
      pkill -f '[g]1_sensor_bridge' 2>/dev/null || true
      pkill -f '[f]ast_lio_g1.launch.py' 2>/dev/null || true
      pkill -f '[f]astlio_mapping' 2>/dev/null || true
      pkill -f '[a]s2/tracker' 2>/dev/null || true
      pkill -f '[n]av2_' 2>/dev/null || true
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

start_console() {
  ensure_container
  docker exec "${CONTAINER}" bash -lc "pkill -f '[w]eb_console.flask_app' 2>/dev/null || true" || true
  sleep 0.5
  echo "[pc2_nav] Starting onboard Web Console API on :${PORT} (brain=http://${WORKSTATION_IP}:8100)..."
  docker exec -d "${CONTAINER}" bash -lc \
    "source /opt/ros/humble/setup.bash && \
     source '${ROOT}/ros2_ws/install/setup.bash' && \
     cd '${ROOT}' && \
     export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp \
            CYCLONEDDS_URI='file://${ROOT}/config/cyclonedds.xml' \
            ROS_DOMAIN_ID='${ROS_DOMAIN_ID:-21}' \
            OPENBLAS_NUM_THREADS='1' \
            OMP_NUM_THREADS='1' \
            AGIBOT_PROJECT_ROOT='${ROOT}' \
            AGIBOT_TOUR_GUIDE_ROOT='${ROOT}' \
            CONSOLE_PORT='${PORT}' \
            CONSOLE_BRIDGE_MODE='ros2' \
            BRAIN_SERVER_URL='http://${WORKSTATION_IP}:8100' \
            WORKSTATION_IP='${WORKSTATION_IP}' \
            X2_AUDIO_WORKSTATION_IP='${X2_AUDIO_WORKSTATION_IP:-${WORKSTATION_IP}}' \
            ROBOT_IP='${ROBOT_IP}' \
            PC2_HOST='127.0.0.1' \
            PC2_SENSOR_PORT='19521' \
            G1_MAPPING_SOURCE_MODE='tcp' \
            X2_NAV_BACKEND='nav2' \
            X2_WAKE_WORD='小宇' \
            X2_WAKE_WORD_REQUIRED='${X2_WAKE_WORD_REQUIRED:-true}' \
            X2_WAKE_WINDOW_S='${X2_WAKE_WINDOW_S:-0}' \
            X2_SPEAK_TEXT_REPLIES='1' \
            ROBOT_TYPE='g1' \
            ENABLE_LOCOMOTION=false \
            ENABLE_GESTURES=false \
            PYTHONPATH='${ROOT}/services:${ROOT}/services/web_console:${ROOT}/ros2_ws/src/agibot_x2_hal:${ROOT}/ros2_ws/src/tour_guide_fsm:${ROOT}/ros2_ws/src/tour_guide_bringup:'\"\${PYTHONPATH:-}\" && \
     exec python3 -u -m web_console.flask_app > '${CONSOLE_LOG}' 2>&1"

  for _ in $(seq 1 35); do
    if curl --noproxy '*' -sf "http://127.0.0.1:${PORT}/api/status" >/dev/null 2>&1; then
      echo "[pc2_nav] Onboard Console READY on http://${ROBOT_IP}:${PORT}/"
      return 0
    fi
    sleep 0.5
  done
  echo "[pc2_nav] Onboard Console startup timed out; tailing logs:" >&2
  tail -n 30 "${CONSOLE_LOG}" >&2 || true
  return 1
}

start_all() {
  echo "[pc2_nav] Starting PC2 host hardware bridges (lidar + vel_bridge + sensor_stream + media_bridge)..."
  CONSOLE_URL="${CONSOLE_URL:-http://127.0.0.1:${PORT}}" "${ROOT}/pc2_g1/run_pc2_agent.sh" start

  ensure_container
  if [ ! -x "${ROOT}/pc2_g1/as2/tracker" ] || [ "${ROOT}/pc2_g1/as2/tracker.cpp" -nt "${ROOT}/pc2_g1/as2/tracker" ] || [ ! -f "${ROOT}/ros2_ws/install/setup.bash" ]; then
    build_ws
  fi

  stop_nav_procs
  sleep 1.0
  rm -f "${ROOT}/logs/nav2_health.json"

  echo "[pc2_nav] Launching onboard G1 Nav2 + AS2 stack (pc2_host=127.0.0.1, CycloneDDS=lo, locomotion=LOCKED)..."
  docker exec -d "${CONTAINER}" bash -lc \
    "source /opt/ros/humble/setup.bash && \
     source '${ROOT}/ros2_ws/install/setup.bash' && \
     export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp \
            CYCLONEDDS_URI='file://${ROOT}/config/cyclonedds.xml' \
            ROS_DOMAIN_ID='${ROS_DOMAIN_ID:-21}' \
            OPENBLAS_NUM_THREADS='1' \
            OMP_NUM_THREADS='1' \
            AGIBOT_PROJECT_ROOT='${ROOT}' \
            AGIBOT_TOUR_GUIDE_ROOT='${ROOT}' \
            PC2_HOST='127.0.0.1' \
            PC2_MEDIA_URL='http://127.0.0.1:19522' \
            BRAIN_SERVER_URL='http://${WORKSTATION_IP}:8100' \
            AS2_TRACKER_BIN='${ROOT}/pc2_g1/as2/tracker' \
            AS2_REG_DIR='${ROOT}/pc2_g1/as2' && \
     exec ros2 launch g1_tour_bridge g1_nav_stack.launch.py \
       mode:=live \
       pc2_host:=127.0.0.1 \
       pc2_media_url:=http://127.0.0.1:19522 \
       enable_locomotion_on_start:=false \
       > '${NAV_LOG}' 2>&1"

  for _ in $(seq 1 45); do
    if [ -f "${ROOT}/logs/nav2_health.json" ] && grep -q '"ready": true' "${ROOT}/logs/nav2_health.json" 2>/dev/null; then
      echo "[pc2_nav] Onboard Nav2 + g1_tour_bridge READY."
      break
    fi
    sleep 0.5
  done

  if ! start_console; then
    tail -n 30 "${NAV_LOG}" >&2 || true
    exit 1
  fi
  exit 0
}

status_all() {
  echo "=== PC2 Host Hardware Bridges ==="
  "${ROOT}/pc2_g1/run_pc2_agent.sh" status || true
  echo "=== PC2 Nav Container ==="
  docker ps -a --filter "name=^/${CONTAINER}$" --format 'container={{.Names}} image={{.Image}} status={{.Status}}'
  if curl --noproxy '*' -sf "http://127.0.0.1:${PORT}/api/status" >/tmp/pc2_nav_st.json 2>/dev/null; then
    python3 -c '
import json
s = json.load(open("/tmp/pc2_nav_st.json"))
nh = s.get("nav2_health") or {}
print("[pc2_nav] UP | state=%s | nav2_ready=%s | loc_ok=%s | loco=%s | estop=%s | pose=%s | block=%s" % (
    s.get("state"), nh.get("ready"), s.get("localization_valid"), s.get("enable_locomotion"),
    s.get("estop"), s.get("robot_pose"), s.get("motion_block_reason")))
'
    rm -f /tmp/pc2_nav_st.json
  else
    echo "[pc2_nav] Onboard Console :${PORT} DOWN"
  fi
}

case "${cmd}" in
  build-image) build_image ;;
  build-ws)    build_ws ;;
  start)           start_all ;;
  restart-console) start_console ;;
  stop)            stop_nav_procs; echo "[pc2_nav] Stopped onboard Nav2 & Console." ;;
  stop-all)    stop_nav_procs; "${ROOT}/pc2_g1/run_pc2_agent.sh" stop; echo "[pc2_nav] Stopped all PC2 nav & hardware bridges." ;;
  status)      status_all ;;
  logs)
    echo "=== pc2_nav_stack.log (last 40) ==="
    tail -n 40 "${NAV_LOG}" 2>/dev/null || true
    echo "=== pc2_console.log (last 30) ==="
    tail -n 30 "${CONSOLE_LOG}" 2>/dev/null || true
    ;;
  *)
    echo "Usage: $0 {build-image|build-ws|start|restart-console|stop|stop-all|status|logs}" >&2
    exit 2
    ;;
esac
