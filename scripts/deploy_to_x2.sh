#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=lib/x2_common.sh
source "${SCRIPT_DIR}/lib/x2_common.sh"
PROJECT_DIR="$(x2_repo_root)"

ROBOT_IP="${ROBOT_IP:-}"
DEFAULT_STATIC_IP="${DEFAULT_STATIC_IP:-192.168.1.200}"
ROBOT_USER="${ROBOT_USER:-run}"
ROBOT_SN="${ROBOT_SN:-X220026BCZ0866}"
REMOTE_DIR="${REMOTE_DIR:-/home/${ROBOT_USER}/agibot_x2_tour_guide}"
BRAIN_PORT="${BRAIN_PORT:-8100}"
BRAIN_IP="${BRAIN_IP:-}"
SKIP_BUILD=0
PRESERVE_POI=1
UNSAFE_OVERWRITE_SCENE=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --robot-ip)
      ROBOT_IP="${2:-}"
      shift 2
      ;;
    --brain-ip)
      BRAIN_IP="${2:-}"
      shift 2
      ;;
    --remote-dir)
      REMOTE_DIR="${2:-}"
      shift 2
      ;;
    --skip-build)
      SKIP_BUILD=1
      shift
      ;;
    --preserve-poi)
      PRESERVE_POI=1
      shift
      ;;
    --unsafe-overwrite-scene)
      UNSAFE_OVERWRITE_SCENE=1
      PRESERVE_POI=0
      shift
      ;;
    -h|--help)
      echo "Usage: $0 [--robot-ip IP] [--brain-ip IP] [--remote-dir DIR] [--skip-build] [--preserve-poi] [--unsafe-overwrite-scene]"
      echo "  NOTE: --preserve-poi is enabled by default to protect onboard scene.yaml, maps, POIs, and knowledge_base."
      exit 0
      ;;
    *)
      echo "Unknown option: $1" >&2
      exit 1
      ;;
  esac
done

if [[ -z "${ROBOT_IP}" ]]; then
  ROBOT_IP="$(x2_discover_robot_ip)"
fi
if [[ -z "${ROBOT_IP}" ]]; then
  echo "[deploy_to_x2] Could not auto-discover X2 Ultra IP via avahi-browse or agi-3.local. Pass --robot-ip <IP>." >&2
  exit 1
fi

if [[ -z "${BRAIN_IP}" ]]; then
  BRAIN_IP="$(x2_detect_workstation_ip "${ROBOT_IP}")"
fi

echo "[deploy_to_x2] Target robot: ${ROBOT_USER}@${ROBOT_IP}:${REMOTE_DIR}"
echo "[deploy_to_x2] Workstation (RTX 5090 D v2) Brain endpoint for robot: http://${BRAIN_IP}:${BRAIN_PORT}"

ssh -o BatchMode=yes -o ConnectTimeout=5 "${ROBOT_USER}@${ROBOT_IP}" "true"

ssh -o BatchMode=yes "${ROBOT_USER}@${ROBOT_IP}" \
  "mkdir -p '${REMOTE_DIR}/config' '${REMOTE_DIR}/data/knowledge_base' '${REMOTE_DIR}/data/audio_cache' '${REMOTE_DIR}/ros2_ws/src' '${REMOTE_DIR}/services/web_console/web_console' '${REMOTE_DIR}/services/scene_graph_3d' '${REMOTE_DIR}/services/robot_mcp' '${REMOTE_DIR}/scripts' '${REMOTE_DIR}/logs'"

RSYNC_OPTS=(-av --delete --exclude='__pycache__' --exclude='*.pyc' --exclude='.pytest_cache')
if [[ "${PRESERVE_POI}" -eq 1 ]]; then
  echo "[deploy_to_x2] --preserve-poi set: keeping remote floor_scene_graph.yaml, custom scenes, and verified motion list untouched."
  rsync "${RSYNC_OPTS[@]}" \
    --exclude='floor_scene_graph.yaml' \
    --exclude='active_scene.yaml' \
    --exclude='cloud_llm_local.yaml' \
    --exclude='robot_actions_verified.yaml' \
    --exclude='scenes/*/scene.yaml' \
    --exclude='scenes/*/maps' \
    --exclude='scenes/*/poi_photos' \
    --exclude='scenes/*/poi_visual_index.json' \
    --exclude='scenes/*/scene_graph_3d.json' \
    --exclude='scenes/*/scene_graph_3d_feats.npz' \
    --exclude='scenes/*/active_map.json' \
    --exclude='*.bak.*' \
    "${PROJECT_DIR}/config/" "${ROBOT_USER}@${ROBOT_IP}:${REMOTE_DIR}/config/"
else
  if [[ "${UNSAFE_OVERWRITE_SCENE}" -ne 1 ]]; then
    echo "[deploy_to_x2] ERROR: refusing to overwrite remote scene config without --unsafe-overwrite-scene." >&2
    exit 1
  fi
  LOCAL_SCENE_SUM="$(sha256sum "${PROJECT_DIR}/config/floor_scene_graph.yaml" | awk '{print $1}')"
  ssh -o BatchMode=yes "${ROBOT_USER}@${ROBOT_IP}" bash -s -- "${REMOTE_DIR}" "${LOCAL_SCENE_SUM}" <<'EOF'
set -eo pipefail
REMOTE_CFG="$1/config/floor_scene_graph.yaml"
LOCAL_SUM="$2"
if [[ -f "${REMOTE_CFG}" ]]; then
  REMOTE_SUM="$(sha256sum "${REMOTE_CFG}" | awk '{print $1}')"
  if [[ "${REMOTE_SUM}" != "${LOCAL_SUM}" ]]; then
    BAK="${REMOTE_CFG}.bak.$(date +%Y%m%d_%H%M%S)"
    cp -a "${REMOTE_CFG}" "${BAK}"
    echo "[deploy_to_x2] WARNING: remote floor_scene_graph.yaml differs from local; backed up to ${BAK}" >&2
  fi
fi
EOF
  rsync "${RSYNC_OPTS[@]}" \
    --exclude='active_scene.yaml' \
    --exclude='cloud_llm_local.yaml' \
    --exclude='robot_actions_verified.yaml' \
    --exclude='scenes/*/scene.yaml' \
    --exclude='scenes/*/maps' \
    --exclude='scenes/*/poi_photos' \
    --exclude='scenes/*/poi_visual_index.json' \
    --exclude='scenes/*/scene_graph_3d.json' \
    --exclude='scenes/*/scene_graph_3d_feats.npz' \
    --exclude='scenes/*/active_map.json' \
    --exclude='*.bak.*' \
    "${PROJECT_DIR}/config/" "${ROBOT_USER}@${ROBOT_IP}:${REMOTE_DIR}/config/"
fi
if [[ "${PRESERVE_POI}" -eq 1 ]]; then
  echo "[deploy_to_x2] --preserve-poi set: keeping remote knowledge_base untouched."
else
  rsync "${RSYNC_OPTS[@]}" "${PROJECT_DIR}/data/knowledge_base/" "${ROBOT_USER}@${ROBOT_IP}:${REMOTE_DIR}/data/knowledge_base/"
fi
if [[ -d "${PROJECT_DIR}/data/audio_cache" ]]; then
  rsync -av --exclude='.gitkeep' "${PROJECT_DIR}/data/audio_cache/" "${ROBOT_USER}@${ROBOT_IP}:${REMOTE_DIR}/data/audio_cache/"
fi
if [[ -d "${PROJECT_DIR}/models/silero_vad" ]]; then
  ssh -o BatchMode=yes "${ROBOT_USER}@${ROBOT_IP}" "mkdir -p '${REMOTE_DIR}/models/silero_vad'"
  rsync -av "${PROJECT_DIR}/models/silero_vad/" "${ROBOT_USER}@${ROBOT_IP}:${REMOTE_DIR}/models/silero_vad/"
fi
rsync "${RSYNC_OPTS[@]}" "${PROJECT_DIR}/ros2_ws/src/" "${ROBOT_USER}@${ROBOT_IP}:${REMOTE_DIR}/ros2_ws/src/"
rsync "${RSYNC_OPTS[@]}" "${PROJECT_DIR}/services/web_console/web_console/" "${ROBOT_USER}@${ROBOT_IP}:${REMOTE_DIR}/services/web_console/web_console/"
rsync "${RSYNC_OPTS[@]}" "${PROJECT_DIR}/services/scene_graph_3d/" "${ROBOT_USER}@${ROBOT_IP}:${REMOTE_DIR}/services/scene_graph_3d/"
rsync "${RSYNC_OPTS[@]}" "${PROJECT_DIR}/services/robot_mcp/" "${ROBOT_USER}@${ROBOT_IP}:${REMOTE_DIR}/services/robot_mcp/"
rsync -av "${PROJECT_DIR}/scripts/start_x2_onboard.sh" "${PROJECT_DIR}/scripts/stop_x2_onboard.sh" "${PROJECT_DIR}/scripts/install_orin_nav2.sh" "${PROJECT_DIR}/scripts/x2_builtin_voice.py" "${PROJECT_DIR}/scripts/probe_x2_motions.py" "${ROBOT_USER}@${ROBOT_IP}:${REMOTE_DIR}/scripts/"
rsync -av "${PROJECT_DIR}/scripts/lib/" "${ROBOT_USER}@${ROBOT_IP}:${REMOTE_DIR}/scripts/lib/"

ssh -o BatchMode=yes "${ROBOT_USER}@${ROBOT_IP}" "chmod +x '${REMOTE_DIR}/scripts/start_x2_onboard.sh' '${REMOTE_DIR}/scripts/stop_x2_onboard.sh' '${REMOTE_DIR}/scripts/install_orin_nav2.sh' '${REMOTE_DIR}/scripts/x2_builtin_voice.py' '${REMOTE_DIR}/scripts/probe_x2_motions.py'"

if [[ "${SKIP_BUILD}" -eq 0 ]]; then
  echo "[deploy_to_x2] Building ROS 2 ARM64 packages on Orin (${ROBOT_IP})..."
  ssh -o BatchMode=yes "${ROBOT_USER}@${ROBOT_IP}" bash -s -- "${REMOTE_DIR}" <<'EOF'
set -eo pipefail
REMOTE_DIR="$1"
set +u
source /agibot/etc/basic_env
source /opt/ros/humble/setup.bash
export AMENT_PREFIX_PATH="/agibot/software/common:/agibot/software/orbbec_camera/orbbec_camera_msgs:${AMENT_PREFIX_PATH:-}"
export PYTHONPATH="/agibot/software/common/local/lib/python3.10/dist-packages:${PYTHONPATH:-}"
export LD_LIBRARY_PATH="/agibot/software/common/lib:${LD_LIBRARY_PATH:-}"
set -u
cd "${REMOTE_DIR}/ros2_ws"
colcon build --symlink-install \
  --packages-select agibot_x2_interfaces agibot_x2_hal tour_guide_fsm tour_guide_bringup
colcon build --symlink-install --packages-select fast_lio terrain_analysis || echo "[deploy_to_x2] WARN: optional fast_lio/terrain_analysis ARM64 build skipped (official SLAM still available)"
EOF
fi

echo "[deploy_to_x2] Sync & ARM64 build complete."
echo "[deploy_to_x2] Onboard start command:"
echo "  ssh ${ROBOT_USER}@${ROBOT_IP} 'BRAIN_SERVER_URL=http://${BRAIN_IP}:${BRAIN_PORT} X2_AUDIO_WORKSTATION_IP=${BRAIN_IP} ${REMOTE_DIR}/scripts/start_x2_onboard.sh'"
echo "[deploy_to_x2] Web Console (工作站服务器转发): http://${BRAIN_IP}:${GATEWAY_PORT:-8090}  (机载直连仅调试用: http://${ROBOT_IP}:${CONSOLE_PORT:-8090})"
