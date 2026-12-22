#!/usr/bin/env bash
set -euo pipefail

# Read-only Foxglove Bridge launcher for workstation inspection / MCAP rosbag2 replay.
# Strictly binds to 127.0.0.1:8765 with ZERO publish/service/parameter write capabilities.
# Never modifies Orin NX or publishes motion commands.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
CONTAINER="${ROS_CONTAINER:-agibot_x2_tour_guide_humble}"
PARAMS_FILE="${REPO_ROOT}/ros2_ws/src/tour_guide_bringup/config/foxglove_readonly.yaml"
PORT="${FOXGLOVE_PORT:-8765}"

if [[ ! -f "${PARAMS_FILE}" ]]; then
  echo "ERROR: Missing Foxglove config: ${PARAMS_FILE}" >&2
  exit 1
fi

echo "[foxglove_readonly] Starting read-only foxglove_bridge on ws://127.0.0.1:${PORT} inside ${CONTAINER}"
echo "[foxglove_readonly] Offline MCAP/rosbag2 replay example:"
echo "  docker exec -it ${CONTAINER} bash -lc 'source /opt/ros/humble/setup.bash && ros2 bag play <bag_dir> --clock'"
exec docker exec -it "${CONTAINER}" bash -lc "
  set +u
  source /opt/ros/humble/setup.bash
  [[ -f '${REPO_ROOT}/ros2_ws/install/setup.bash' ]] && source '${REPO_ROOT}/ros2_ws/install/setup.bash'
  set -u
  exec ros2 run foxglove_bridge foxglove_bridge --ros-args --params-file '${PARAMS_FILE}' -p port:=${PORT}
"
