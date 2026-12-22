#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=lib/x2_common.sh
source "${SCRIPT_DIR}/lib/x2_common.sh"
PROJECT_DIR="$(x2_repo_root)"
LOG_DIR="${PROJECT_DIR}/logs/audit"
mkdir -p "${LOG_DIR}"

RUN_ROS=0
RUN_BRAIN=0
RUN_INT=0
RUN_OFFLINE=0

if [[ $# -eq 0 ]]; then
  RUN_ROS=1
  RUN_BRAIN=1
else
  while [[ $# -gt 0 ]]; do
    case "$1" in
      --ros) RUN_ROS=1; shift ;;
      --brain) RUN_BRAIN=1; shift ;;
      --integration) RUN_INT=1; shift ;;
      --offline) RUN_OFFLINE=1; shift ;;
      --all) RUN_ROS=1; RUN_BRAIN=1; RUN_OFFLINE=1; shift ;;
      -h|--help)
        echo "Usage: $0 [--ros] [--brain] [--integration] [--offline] [--all]"
        exit 0
        ;;
      *)
        echo "Unknown option: $1" >&2
        exit 2
        ;;
    esac
  done
fi

SCENE_FILE="config/scenes/floor_18f/scene.yaml"
MAPS_DIR="config/scenes/floor_18f/maps"

snapshot_field_hashes() {
  local s_hash m_hash_zh m_hash_c
  (
    cd "${PROJECT_DIR}"
    s_hash="$(sha256sum "${SCENE_FILE}" | awk '{print $1}')"
    m_hash_zh="$(LC_ALL=zh_CN.utf8 bash -c "find '${MAPS_DIR}' -type f | sort | xargs sha256sum | sha256sum" | awk '{print $1}')"
    m_hash_c="$(LC_ALL=C bash -c "find '${MAPS_DIR}' -type f | sort | xargs sha256sum | sha256sum" | awk '{print $1}')"
    printf 'scene=%s maps_zh=%s maps_c=%s\n' "${s_hash}" "${m_hash_zh}" "${m_hash_c}"
  )
}

PRE_HASHES="$(snapshot_field_hashes)"
echo "[test_all] Field baseline hashes: ${PRE_HASHES}"

verify_field_hashes_on_exit() {
  local rc=$?
  local post_hashes
  post_hashes="$(snapshot_field_hashes 2>/dev/null || echo 'HASH_READ_ERROR')"
  if [[ "${PRE_HASHES}" != "${post_hashes}" ]]; then
    echo "[test_all] ERROR: Field data hashes changed! before=[${PRE_HASHES}] after=[${post_hashes}] (rc=${rc})" >&2
    exit 1
  fi
  echo "[test_all] Field hashes verified unchanged (rc=${rc}): ${post_hashes}"
}
trap verify_field_hashes_on_exit EXIT

COMMON_PYPATH="${PROJECT_DIR}:${PROJECT_DIR}/services:${PROJECT_DIR}/services/brain_server:${PROJECT_DIR}/services/web_console:${PROJECT_DIR}/ros2_ws/src/agibot_x2_hal:${PROJECT_DIR}/ros2_ws/src/tour_guide_fsm:${PROJECT_DIR}/ros2_ws/src/tour_guide_bringup:${PROJECT_DIR}/data/knowledge_base"

if [[ "${RUN_ROS}" -eq 1 ]]; then
  echo "[test_all] Running FULL tests/ inside agibot_x2_tour_guide_humble..."
  docker exec agibot_x2_tour_guide_humble bash -lc "
    set -eo pipefail
    set +u
    source /opt/ros/humble/setup.bash
    if [[ -f '${PROJECT_DIR}/ros2_ws/install/setup.bash' ]]; then
      source '${PROJECT_DIR}/ros2_ws/install/setup.bash'
    fi
    set -u
    cd '${PROJECT_DIR}'
    export AGIBOT_PROJECT_ROOT='${PROJECT_DIR}'
    export AGIBOT_TEST_DISABLE_BRAIN_SYNC=1
    export NO_PROXY='localhost,127.0.0.1,::1'
    export no_proxy='localhost,127.0.0.1,::1'
    export PYTEST_DISABLE_PLUGIN_AUTOLOAD=1
    export PYTHONPATH='${COMMON_PYPATH}':\"\${PYTHONPATH:-}\"
    python3 -m pytest -p no:cacheprovider -v tests/
  " 2>&1 | tee "${LOG_DIR}/pytest_ros.log"
fi

if [[ "${RUN_BRAIN}" -eq 1 ]]; then
  echo "[test_all] Running FULL tests/ inside tour_guide_brain..."
  docker exec -u root tour_guide_brain bash -lc "
    set -eo pipefail
    cd '${PROJECT_DIR}'
    unset BRAIN_BACKEND || true
    export AGIBOT_PROJECT_ROOT='${PROJECT_DIR}'
    export AGIBOT_TEST_DISABLE_BRAIN_SYNC=1
    export NO_PROXY='localhost,127.0.0.1,::1'
    export no_proxy='localhost,127.0.0.1,::1'
    export PYTHONPATH='${COMMON_PYPATH}'
    /opt/venvs/modular/bin/python -m pytest -p no:cacheprovider -v tests/
  " 2>&1 | tee "${LOG_DIR}/pytest_brain.log"
fi

if [[ "${RUN_OFFLINE}" -eq 1 ]]; then
  echo "[test_all] Running shell & python static checks..."
  for sh_file in "${PROJECT_DIR}"/scripts/*.sh "${PROJECT_DIR}"/scripts/lib/*.sh; do
    [[ -f "${sh_file}" ]] && bash -n "${sh_file}"
  done
  PYTHONPYCACHEPREFIX=/tmp/x2_pycache python3 -m py_compile \
    "${PROJECT_DIR}/ros2_ws/src/agibot_x2_hal/agibot_x2_hal/nav2_cmd_vel_bridge.py" \
    "${PROJECT_DIR}/ros2_ws/src/agibot_x2_hal/agibot_x2_hal/lidar_safety.py" \
    "${PROJECT_DIR}/ros2_ws/src/agibot_x2_hal/agibot_x2_hal/aimdk_x2_hal.py" \
    "${PROJECT_DIR}/ros2_ws/src/agibot_x2_hal/agibot_x2_hal/hal_gesture_mixin.py" \
    "${PROJECT_DIR}/ros2_ws/src/tour_guide_bringup/tour_guide_bringup/prior_reloc.py" \
    "${PROJECT_DIR}/ros2_ws/src/tour_guide_bringup/tour_guide_bringup/prior_reloc_node.py" \
    "${PROJECT_DIR}/ros2_ws/src/tour_guide_bringup/tour_guide_bringup/nav2_map_export.py" \
    "${PROJECT_DIR}/services/web_console/web_console/server_gateway.py" \
    "${PROJECT_DIR}/services/web_console/web_console/flask_app.py" \
    "${PROJECT_DIR}/services/web_console/web_console/voice_session.py" \
    "${PROJECT_DIR}/services/brain_server/brain_server/adapters/local_omni.py" \
    "${PROJECT_DIR}/services/brain_server/brain_server/adapters/prompt_builder.py"
fi

if [[ "${RUN_INT}" -eq 1 ]]; then
  echo "[test_all] Running live isolated simulation E2E (tests/test_e2e_mvp_loop.py)..."
  RUN_E2E_LIVE=1 /opt/venvs/modular/bin/python -m pytest -p no:cacheprovider -v tests/test_e2e_mvp_loop.py 2>&1 | tee "${LOG_DIR}/pytest_e2e.log" || \
  docker exec tour_guide_brain bash -lc "cd '${PROJECT_DIR}' && RUN_E2E_LIVE=1 NO_PROXY='localhost,127.0.0.1,::1' /opt/venvs/modular/bin/python -m pytest -p no:cacheprovider -v tests/test_e2e_mvp_loop.py" 2>&1 | tee "${LOG_DIR}/pytest_e2e.log"
fi
