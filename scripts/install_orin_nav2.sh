#!/usr/bin/env bash
set -eo pipefail

# Install ROS 2 Humble Navigation2 packages on Orin NX (arm64) or x86_64 workstation.
# Strictly avoids modifying /agibot/software or unrelated system services.

echo "[install_orin_nav2] Checking ROS 2 Humble environment..."
if [[ ! -f /opt/ros/humble/setup.bash ]]; then
  echo "[install_orin_nav2] ERROR: /opt/ros/humble/setup.bash not found." >&2
  exit 1
fi

set +u
source /opt/ros/humble/setup.bash
set -u

PKGS=(
  ros-humble-navigation2
  ros-humble-nav2-bringup
  ros-humble-nav2-mppi-controller
  ros-humble-pointcloud-to-laserscan
)

echo "[install_orin_nav2] Installing: ${PKGS[*]}"
SUDO=""
if [[ "${EUID:-$(id -u)}" -ne 0 ]]; then
  SUDO="sudo"
fi

${SUDO} apt-get update
${SUDO} apt-get install -y --no-install-recommends "${PKGS[@]}"

echo "[install_orin_nav2] Verifying installed packages and shared-library linkage..."
ros2 pkg prefix nav2_bringup
ros2 pkg prefix nav2_mppi_controller
ros2 pkg prefix nav2_smac_planner
ros2 pkg prefix pointcloud_to_laserscan

NAV2_BINS=(
  "/opt/ros/humble/lib/nav2_lifecycle_manager/lifecycle_manager"
  "/opt/ros/humble/lib/nav2_controller/controller_server"
  "/opt/ros/humble/lib/nav2_planner/planner_server"
  "/opt/ros/humble/lib/nav2_bt_navigator/bt_navigator"
  "/opt/ros/humble/lib/nav2_velocity_smoother/velocity_smoother"
  "/opt/ros/humble/lib/nav2_map_server/map_server"
)
MISSING_LIBS=""
for bin in "${NAV2_BINS[@]}"; do
  if [[ ! -x "${bin}" ]]; then
    MISSING_LIBS="${MISSING_LIBS}missing_bin:${bin}; "
  else
    NOT_FOUND="$(ldd "${bin}" 2>&1 | grep "not found" || true)"
    if [[ -n "${NOT_FOUND}" ]]; then
      MISSING_LIBS="${MISSING_LIBS}${bin}=>${NOT_FOUND}; "
    fi
  fi
done
if [[ -n "${MISSING_LIBS}" ]]; then
  echo "[install_orin_nav2] ERROR: Nav2 shared-library linkage incomplete: ${MISSING_LIBS}" >&2
  echo "[install_orin_nav2] Hint: inspect diagnostic-updater / nav2 package ABI alignment (e.g. apt-cache policy ros-humble-diagnostic-updater)." >&2
  exit 1
fi

echo "[install_orin_nav2] SUCCESS: Nav2 + MPPI + SmacPlanner2D + shared libraries verified on $(uname -m)."
