#!/usr/bin/env bash
# Sync G1 Tour Guide navigation code & 18F AS2 map assets from 5090 -> PC2 (/home/unitree/g1_tour_guide).
# Usage:
#   ./scripts/deploy_nav_to_pc2.sh [--build-image] [--build-ws] [--start]
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
PC2_SSH="${PC2_SSH:-pc2}"
REMOTE_ROOT="${PC2_REMOTE_ROOT:-/home/unitree/g1_tour_guide}"
AS2_PLANES_SRC="${AS2_PLANES_SRC:-/home/swf/ROBOT/from_4090/g1-nav2-20261218/planes}"
AS2_MAP_DIR_SRC="${AS2_MAP_DIR_SRC:-/home/swf/ROBOT/from_4090/robot_console_data/maps/explore_1201_0551}"

DO_BUILD_IMAGE=0
DO_BUILD_WS=0
DO_START=0
for arg in "$@"; do
  case "$arg" in
    --build-image) DO_BUILD_IMAGE=1 ;;
    --build-ws)    DO_BUILD_WS=1 ;;
    --start)       DO_START=1 ;;
    -h|--help)
      echo "Usage: $0 [--build-image] [--build-ws] [--start]"
      exit 0
      ;;
    *)
      echo "Unknown option: $arg" >&2
      exit 2
      ;;
  esac
done

echo "=== 1. Check PC2 connectivity (${PC2_SSH}) ==="
ssh -o ConnectTimeout=6 "${PC2_SSH}" "mkdir -p '${REMOTE_ROOT}/docker' '${REMOTE_ROOT}/config' '${REMOTE_ROOT}/pc2_g1' '${REMOTE_ROOT}/ros2_ws/src' '${REMOTE_ROOT}/services' '${REMOTE_ROOT}/data/as2/explore_1201_0551' '${REMOTE_ROOT}/logs' && echo 'Connected:' \$(hostname) \$(uname -m)"

echo "=== 2. Sync Docker, config, pc2_g1, ROS 2 packages & services ==="
rsync -av "${ROOT}/docker/Dockerfile.g1.pc2.nav" "${PC2_SSH}:${REMOTE_ROOT}/docker/"
rsync -av --exclude 'maps_x2_archive' --exclude '*.bag' "${ROOT}/config/" "${PC2_SSH}:${REMOTE_ROOT}/config/"
rsync -av --exclude 'logs' --exclude 'tracker' --exclude 'g1_pc2_vel_bridge' --exclude 'g1_enable_lidar' --exclude 'g1_list_arm_actions' "${ROOT}/pc2_g1/" "${PC2_SSH}:${REMOTE_ROOT}/pc2_g1/"
rsync -av --exclude '__pycache__' --exclude '*.pyc' \
  "${ROOT}/ros2_ws/src/agibot_x2_interfaces" \
  "${ROOT}/ros2_ws/src/g1_tour_bridge" \
  "${ROOT}/ros2_ws/src/fast_lio" \
  "${ROOT}/ros2_ws/src/agibot_x2_hal" \
  "${ROOT}/ros2_ws/src/tour_guide_fsm" \
  "${ROOT}/ros2_ws/src/tour_guide_bringup" \
  "${PC2_SSH}:${REMOTE_ROOT}/ros2_ws/src/"
rsync -av --exclude 'node_modules' --exclude '__pycache__' --exclude '*.pyc' --exclude 'frontend/src' \
  "${ROOT}/services/" "${PC2_SSH}:${REMOTE_ROOT}/services/"

echo "=== 3. Sync AS2 prior map assets (planes + explore_1201_0551) ==="
if [ -f "${AS2_PLANES_SRC}" ]; then
  rsync -av "${AS2_PLANES_SRC}" "${PC2_SSH}:${REMOTE_ROOT}/data/as2/planes"
else
  echo "[WARN] AS2 planes file not found at ${AS2_PLANES_SRC}" >&2
fi
if [ -d "${AS2_MAP_DIR_SRC}" ]; then
  rsync -av "${AS2_MAP_DIR_SRC}/" "${PC2_SSH}:${REMOTE_ROOT}/data/as2/explore_1201_0551/"
else
  echo "[WARN] AS2 map dir not found at ${AS2_MAP_DIR_SRC}" >&2
fi

ssh "${PC2_SSH}" "chmod +x '${REMOTE_ROOT}/pc2_g1/run_pc2_agent.sh' '${REMOTE_ROOT}/pc2_g1/run_pc2_nav.sh' '${REMOTE_ROOT}/pc2_g1/setup_pc2_wifi_stability.sh' '${REMOTE_ROOT}/pc2_g1/g1_pc2_sensor_stream.py' '${REMOTE_ROOT}/pc2_g1/g1_pc2_media_bridge.py'"

if [ "${DO_BUILD_IMAGE}" -eq 1 ]; then
  echo "=== 4. Building ARM64 Docker image on PC2 ==="
  ssh "${PC2_SSH}" "'${REMOTE_ROOT}/pc2_g1/run_pc2_nav.sh' build-image"
fi

if [ "${DO_BUILD_WS}" -eq 1 ]; then
  echo "=== 5. Compiling aarch64 AS2 tracker & ROS 2 workspace on PC2 ==="
  ssh "${PC2_SSH}" "'${REMOTE_ROOT}/pc2_g1/run_pc2_nav.sh' build-ws"
fi

if [ "${DO_START}" -eq 1 ]; then
  echo "=== 6. Starting onboard PC2 navigation stack (locomotion LOCKED) ==="
  ssh "${PC2_SSH}" "'${REMOTE_ROOT}/pc2_g1/run_pc2_nav.sh' start"
fi

echo "[deploy_nav_to_pc2] Done."
