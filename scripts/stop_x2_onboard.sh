#!/usr/bin/env bash
set -eo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=lib/x2_common.sh
source "${SCRIPT_DIR}/lib/x2_common.sh"
PROJECT_DIR="$(x2_repo_root)"
LOG_DIR="${PROJECT_DIR}/logs"
SKIP_VOICE_RESTORE=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --skip-voice-restore)
      SKIP_VOICE_RESTORE=1
      shift
      ;;
    *)
      echo "Usage: $0 [--skip-voice-restore]" >&2
      exit 1
      ;;
  esac
done

echo "[stop_x2_onboard] Sending SIGINT to tour_guide processes (preserving AimDK services)..."

for pidfile in "${LOG_DIR}/web_console_flask.pid" "${LOG_DIR}/real_x2_ros2.pid" "${LOG_DIR}/nav2_x2.pid" "${LOG_DIR}/official_slam.pid" "${LOG_DIR}/official_map_manager.pid"; do
  if [[ -f "${pidfile}" ]]; then
    pid="$(cat "${pidfile}" 2>/dev/null || true)"
    if [[ -n "${pid}" ]] && kill -0 "${pid}" 2>/dev/null; then
      kill -INT -- "-${pid}" 2>/dev/null || kill -INT "${pid}" 2>/dev/null || true
    fi
  fi
done

for pattern in \
  "web_console.flask_app" \
  "tour_guide_bringup real_x2" \
  "nav2_x2.launch.py" \
  "x2_nav2_cmd_vel_bridge" \
  "fast_lio_x2.launch.py" \
  "fastlio_mapping" \
  "terrainAnalysis" \
  "prior_reloc_node" \
  "x2_imu_preprocessor_node" \
  "x2_multimodal_bridge" \
  "tour_guide_fsm" \
  "agibot_x2_hal"
do
  pkill -INT -f "${pattern}" 2>/dev/null || true
done

ALL_PROC_REGEX="web_console.flask_app|tour_guide_bringup real_x2|nav2_x2.launch.py|x2_nav2_cmd_vel_bridge|fast_lio_x2.launch.py|fastlio_mapping|x2_imu_preprocessor_node|x2_multimodal_bridge|tour_guide_fsm|agibot_x2_hal|terrainAnalysis|prior_reloc_node"

for _ in $(seq 1 30); do
  if ! pgrep -f "${ALL_PROC_REGEX}" >/dev/null 2>&1; then
    break
  fi
  sleep 0.2
done

if pgrep -f "${ALL_PROC_REGEX}" >/dev/null 2>&1; then
  echo "[stop_x2_onboard] Force-terminating remaining tour_guide processes..."
  pkill -TERM -f "${ALL_PROC_REGEX}" 2>/dev/null || true
  sleep 1
  pkill -KILL -f "${ALL_PROC_REGEX}" 2>/dev/null || true
fi

rm -f "${LOG_DIR}/web_console_flask.pid" "${LOG_DIR}/real_x2_ros2.pid" "${LOG_DIR}/nav2_x2.pid" "${LOG_DIR}/official_slam.pid" "${LOG_DIR}/official_map_manager.pid"

if [[ "${SKIP_VOICE_RESTORE}" -eq 0 && -f "/agibot/etc/basic_env" ]]; then
  x2_source_onboard_env "${PROJECT_DIR}"
  if [[ -f "${PROJECT_DIR}/scripts/x2_builtin_voice.py" ]]; then
    echo "[stop_x2_onboard] Restoring built-in X2 voice interaction to 'normal' (soc2 agent reload)..."
    python3 "${PROJECT_DIR}/scripts/x2_builtin_voice.py" on || true
  fi
fi

echo "[stop_x2_onboard] Done."
