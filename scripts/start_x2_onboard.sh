#!/usr/bin/env bash
set -eo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=lib/x2_common.sh
source "${SCRIPT_DIR}/lib/x2_common.sh"
PROJECT_DIR="$(x2_repo_root)"
LOG_DIR="${PROJECT_DIR}/logs"
mkdir -p "${LOG_DIR}"

BRAIN_SERVER_URL="${BRAIN_SERVER_URL:-http://192.168.1.105:8100}"
BRAIN_HOST="$(echo "${BRAIN_SERVER_URL}" | sed -E 's|^https?://([^:/]+).*|\1|')"
export X2_AUDIO_WORKSTATION_IP="${X2_AUDIO_WORKSTATION_IP:-${WORKSTATION_IP:-${BRAIN_HOST:-192.168.1.105}}}"
CONSOLE_PORT="${CONSOLE_PORT:-8090}"
CONSOLE_URL="${CONSOLE_URL:-http://127.0.0.1:${CONSOLE_PORT}}"
ONBOARD_LOCATOR_URL="${ONBOARD_LOCATOR_URL:-http://127.0.0.1:8095}"
if [[ -z "${ONBOARD_PUBLIC_LOCATOR_URL:-}" ]]; then
  LAN_IP="$(ip -4 route get "${BRAIN_HOST}" 2>/dev/null | sed -n 's/.*src \([0-9.]*\).*/\1/p' | head -n1 || true)"
  if [[ -n "${LAN_IP}" && "${LAN_IP}" != "127.0.0.1" ]]; then
    ONBOARD_PUBLIC_LOCATOR_URL="http://${LAN_IP}:8095"
  fi
fi
ENABLE_LOCOMOTION="${ENABLE_LOCOMOTION:-false}"
ENABLE_GESTURES="${ENABLE_GESTURES:-false}"
DISABLE_BUILTIN_CLOUD="${DISABLE_BUILTIN_CLOUD:-true}"
PREFER_OFFICIAL_NAV="${PREFER_OFFICIAL_NAV:-true}"
X2_NAV_BACKEND="${X2_NAV_BACKEND:-nav2}"
X2_ASR_MIN_RMS="${X2_ASR_MIN_RMS:-15.0}"
AUTO_START_NAV2="${AUTO_START_NAV2:-true}"
AUTO_START_OFFICIAL_SLAM="${AUTO_START_OFFICIAL_SLAM:-false}"
AUTO_START_LOCALIZATION="${AUTO_START_LOCALIZATION:-true}"
X2_AUTO_LOAD_ACTIVE_MAP="${X2_AUTO_LOAD_ACTIVE_MAP:-1}"
X2_SPEAK_TEXT_REPLIES="${X2_SPEAK_TEXT_REPLIES:-1}"
X2_VQE_STITCH_WINDOW_S="${X2_VQE_STITCH_WINDOW_S:-0.55}"
X2_VQE_MIN_RMS="${X2_VQE_MIN_RMS:-38.0}"
X2_BARGE_IN_MIN_RMS="${X2_BARGE_IN_MIN_RMS:-260.0}"
X2_NEUTRAL_GESTURE_MOTION="${X2_NEUTRAL_GESTURE_MOTION:-3028}"
X2_NEUTRAL_GESTURE_AREA="${X2_NEUTRAL_GESTURE_AREA:-11}"
CONSOLE_BRIDGE_MODE="${CONSOLE_BRIDGE_MODE:-ros2}"
export X2_NAV_BACKEND X2_ASR_MIN_RMS X2_VQE_STITCH_WINDOW_S X2_VQE_MIN_RMS X2_BARGE_IN_MIN_RMS X2_NEUTRAL_GESTURE_MOTION X2_NEUTRAL_GESTURE_AREA

if pgrep -f "${PROJECT_DIR}/ros2_ws|tour_guide_bringup real_x2|web_console.flask_app" >/dev/null 2>&1; then
  echo "[start_x2_onboard] Stopping previous tour_guide onboard processes (keeping current voice mode)..."
  "${SCRIPT_DIR}/stop_x2_onboard.sh" --skip-voice-restore || true
fi

unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY all_proxy || true
export NO_PROXY="localhost,127.0.0.1,::1,192.168.1.0/24,10.0.1.0/24"
export AGIBOT_TOUR_GUIDE_ROOT="${PROJECT_DIR}"
export AGIBOT_PROJECT_ROOT="${PROJECT_DIR}"

x2_source_onboard_env "${PROJECT_DIR}"

if [[ "${DISABLE_BUILTIN_CLOUD}" == "true" && -f "${PROJECT_DIR}/scripts/x2_builtin_voice.py" ]]; then
  echo "[start_x2_onboard] Ensuring built-in X2 cloud voice is switched to only_voice (soc2 agent reload)..."
  python3 "${PROJECT_DIR}/scripts/x2_builtin_voice.py" off || true
fi

if [[ "${AUTO_START_OFFICIAL_SLAM}" == "true" && -f "/agibot/software/nav/scripts/slam/start_slam.sh" && -x "/agibot/software/nav/bin/slam" ]]; then
  set +u
  if [[ -f "/agibot/software/entry/cfg/env.sh" ]]; then
    source /agibot/software/entry/cfg/env.sh
  fi
  export AGIBOT_MQTT_BROKER_IP="${AGIBOT_MQTT_BROKER_IP:-10.0.1.40}"
  set -u
  if ! pgrep -f "slam_config\.yaml|/agibot/software/nav/bin/slam|start_slam\.sh" >/dev/null 2>&1; then
    echo "[start_x2_onboard] Auto-starting official Agibot SLAM (/agibot/software/nav/scripts/slam/start_slam.sh)..."
    setsid /agibot/software/nav/scripts/slam/start_slam.sh < /dev/null > "${LOG_DIR}/official_slam.log" 2>&1 &
    echo "$!" > "${LOG_DIR}/official_slam.pid"
  else
    echo "[start_x2_onboard] Official Agibot SLAM already running."
  fi
  if [[ -f "/agibot/software/nav/scripts/map_manager/start_map_manager.sh" ]] && ! pgrep -f "map_manager_config\.yaml|bin/map_manager|start_map_manager\.sh" >/dev/null 2>&1; then
    echo "[start_x2_onboard] Auto-starting official Agibot MapManager (/agibot/software/nav/scripts/map_manager/start_map_manager.sh)..."
    setsid /agibot/software/nav/scripts/map_manager/start_map_manager.sh < /dev/null > "${LOG_DIR}/official_map_manager.log" 2>&1 &
    echo "$!" > "${LOG_DIR}/official_map_manager.pid"
  fi
fi

echo "[start_x2_onboard] Launching real_x2.launch.py (locomotion=${ENABLE_LOCOMOTION}, gestures=${ENABLE_GESTURES}, disable_builtin_cloud=${DISABLE_BUILTIN_CLOUD})..."
setsid ros2 launch tour_guide_bringup real_x2.launch.py \
  brain_server_url:="${BRAIN_SERVER_URL}" \
  console_url:="${CONSOLE_URL}" \
  enable_locomotion:="${ENABLE_LOCOMOTION}" \
  enable_gestures:="${ENABLE_GESTURES}" \
  disable_builtin_cloud:="${DISABLE_BUILTIN_CLOUD}" \
  prefer_official_nav:="${PREFER_OFFICIAL_NAV}" \
  < /dev/null > "${LOG_DIR}/real_x2_ros2.log" 2>&1 &
ROS_PID=$!
echo "${ROS_PID}" > "${LOG_DIR}/real_x2_ros2.pid"

NAV2_HEALTH_JSON="${LOG_DIR}/nav2_health.json"
rm -f "${NAV2_HEALTH_JSON}" 2>/dev/null || true

if [[ "${AUTO_START_NAV2}" == "true" && "${X2_NAV_BACKEND}" == "nav2" ]]; then
  if ros2 pkg prefix nav2_bringup >/dev/null 2>&1; then
    NAV2_LDD_ERR="$(python3 - <<'PY'
import subprocess
from pathlib import Path
bins = [
    "/opt/ros/humble/lib/nav2_lifecycle_manager/lifecycle_manager",
    "/opt/ros/humble/lib/nav2_controller/controller_server",
    "/opt/ros/humble/lib/nav2_planner/planner_server",
    "/opt/ros/humble/lib/nav2_bt_navigator/bt_navigator",
    "/opt/ros/humble/lib/nav2_velocity_smoother/velocity_smoother",
    "/opt/ros/humble/lib/nav2_map_server/map_server",
]
errs = []
for b in bins:
    p = Path(b)
    if not p.is_file():
        errs.append(f"missing_binary:{p.name}")
        continue
    out = subprocess.check_output(["ldd", b], stderr=subprocess.STDOUT, text=True)
    for line in out.splitlines():
        if "not found" in line:
            errs.append(f"{p.name}:{line.strip()}")
print("; ".join(errs))
PY
)"
    if [[ -n "${NAV2_LDD_ERR}" ]]; then
      echo "[start_x2_onboard] ERROR: Nav2 dynamic library check failed: ${NAV2_LDD_ERR}" >&2
      python3 - "${NAV2_HEALTH_JSON}" "${NAV2_LDD_ERR}" <<'PY'
import json, sys, time
from pathlib import Path
Path(sys.argv[1]).write_text(json.dumps({
    "available": False, "ready": False, "reason": "nav2_missing_shared_library",
    "detail": sys.argv[2], "ts": round(time.time(), 3)
}, ensure_ascii=False, indent=2), encoding="utf-8")
PY
    else
      NAV2_OUT_DIR="/tmp/x2_nav2_map_$$"
      if python3 -m tour_guide_bringup.nav2_map_export \
        --project-root "${PROJECT_DIR}" \
        --out-dir "${NAV2_OUT_DIR}" > "${LOG_DIR}/nav2_map_export.log" 2>&1 && [[ -f "${NAV2_OUT_DIR}/map.yaml" ]]; then
        NAV2_MAP_ARGS="map_yaml:=${NAV2_OUT_DIR}/map.yaml keepout_yaml:=${NAV2_OUT_DIR}/keepout_mask.yaml"
        echo "[start_x2_onboard] Launching Nav2 (MPPI + SmacPlanner2D + safety bridge)..."
        setsid ros2 launch tour_guide_bringup nav2_x2.launch.py ${NAV2_MAP_ARGS} \
          < /dev/null > "${LOG_DIR}/nav2_x2.log" 2>&1 &
        NAV2_PID=$!
        echo "${NAV2_PID}" > "${LOG_DIR}/nav2_x2.pid"
        python3 - "${NAV2_HEALTH_JSON}" "${NAV2_OUT_DIR}" "${NAV2_PID}" <<'PY'
import json, os, sys, time
from pathlib import Path

out_path, map_dir, pid_s = Path(sys.argv[1]), sys.argv[2], int(sys.argv[3])
req_nodes = [
    "controller_server",
    "planner_server",
    "bt_navigator",
    "velocity_smoother",
    "map_server",
    "x2_nav2_cmd_vel_bridge",
]
checks = {
    "process_alive": False,
    "action_server": False,
    "lifecycle_active": False,
    "safety_bridge_status": False,
    "tf_present": False,
    "localization_odom_present": False,
    "map_exported": Path(map_dir, "map.yaml").is_file(),
}
detail = {}
deadline = time.monotonic() + 10.0

def _pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False

try:
    import rclpy
    from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy
    from lifecycle_msgs.srv import GetState
    from std_msgs.msg import String as RosString

    rclpy.init()
    node = rclpy.create_node("x2_nav2_health_probe")
    bridge_msg = []
    qos = QoSProfile(
        depth=1,
        history=HistoryPolicy.KEEP_LAST,
        reliability=ReliabilityPolicy.RELIABLE,
        durability=DurabilityPolicy.TRANSIENT_LOCAL,
    )
    node.create_subscription(RosString, "/x2/nav2_safety_bridge_status", lambda m: bridge_msg.append(m.data), qos)
    clients = {
        n: node.create_client(GetState, f"/{n}/get_state")
        for n in ("controller_server", "planner_server", "bt_navigator", "velocity_smoother", "map_server")
    }
    try:
        while time.monotonic() < deadline:
            checks["process_alive"] = _pid_alive(pid_s)
            if not checks["process_alive"]:
                break
            rclpy.spin_once(node, timeout_sec=0.25)
            names_and_ns = {n for n, _ in node.get_node_names_and_namespaces()}
            topic_map = dict(node.get_topic_names_and_types())
            srv_map = dict(node.get_service_names_and_types())
            checks["action_server"] = "/navigate_to_pose/_action/send_goal" in srv_map
            checks["safety_bridge_status"] = bool(bridge_msg) and ("x2_nav2_cmd_vel_bridge" in names_and_ns)
            checks["tf_present"] = "/tf" in topic_map
            checks["localization_odom_present"] = "/slam/localized_odom" in topic_map
            lc_states = {}
            all_active = True
            for n, cli in clients.items():
                if not cli.service_is_ready():
                    lc_states[n] = "unavailable"
                    all_active = False
                    continue
                fut = cli.call_async(GetState.Request())
                rclpy.spin_until_future_complete(node, fut, timeout_sec=0.4)
                if fut.done() and fut.result() is not None:
                    st = fut.result().current_state
                    lc_states[n] = f"{st.label}({st.id})"
                    if int(st.id) != 3:
                        all_active = False
                else:
                    lc_states[n] = "timeout"
                    all_active = False
            checks["lifecycle_active"] = all_active
            detail = {
                "nodes_missing": [n for n in req_nodes if n not in names_and_ns],
                "lifecycle_states": lc_states,
                "bridge_last_reason": json.loads(bridge_msg[-1]).get("reason") if bridge_msg else "no_status",
            }
            if checks["lifecycle_active"] and checks["action_server"] and checks["safety_bridge_status"] and checks["map_exported"]:
                break
            time.sleep(0.3)
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
except Exception as exc:
    checks["process_alive"] = _pid_alive(pid_s)
    detail = {"probe_error": str(exc)}

ready = bool(
    checks["process_alive"]
    and checks["map_exported"]
    and checks["lifecycle_active"]
    and checks["action_server"]
    and checks["safety_bridge_status"]
)
if not checks["process_alive"]:
    reason = "nav2_launch_exited_early"
elif not checks["map_exported"]:
    reason = "nav2_map_export_failed"
elif not checks["lifecycle_active"]:
    reason = "nav2_lifecycle_not_active"
elif not checks["action_server"]:
    reason = "nav2_action_server_unavailable"
elif not checks["safety_bridge_status"]:
    reason = "nav2_safety_bridge_unavailable"
else:
    reason = "ready"

out_path.write_text(json.dumps({
    "available": bool(checks["process_alive"]),
    "ready": ready,
    "reason": reason,
    "checks": checks,
    "detail": detail,
    "map_dir": map_dir,
    "ts": round(time.time(), 3),
}, ensure_ascii=False, indent=2), encoding="utf-8")
if not ready:
    print(f"[start_x2_onboard] WARN: Nav2 not ready (reason={reason}); non-navigation functions continue degraded.", flush=True)
PY
      else
        echo "[start_x2_onboard] ERROR: Nav2 map export failed (refusing stale /tmp map; see ${LOG_DIR}/nav2_map_export.log)." >&2
        rm -rf "${NAV2_OUT_DIR}"
        python3 - "${NAV2_HEALTH_JSON}" <<'PY'
import json, sys, time
from pathlib import Path
Path(sys.argv[1]).write_text(json.dumps({
    "available": False, "ready": False, "reason": "nav2_map_export_failed",
    "detail": "Check logs/nav2_map_export.log", "ts": round(time.time(), 3)
}, ensure_ascii=False, indent=2), encoding="utf-8")
PY
      fi
    fi
  else
    echo "[start_x2_onboard] WARN: nav2_bringup not installed; run scripts/install_orin_nav2.sh on Orin." >&2
    python3 - "${NAV2_HEALTH_JSON}" <<'PY'
import json, sys, time
from pathlib import Path
Path(sys.argv[1]).write_text(json.dumps({
    "available": False, "ready": False, "reason": "nav2_bringup_not_installed",
    "detail": "Run scripts/install_orin_nav2.sh on Orin", "ts": round(time.time(), 3)
}, ensure_ascii=False, indent=2), encoding="utf-8")
PY
  fi
fi

sleep 2

echo "[start_x2_onboard] Starting Flask Web Console on 0.0.0.0:${CONSOLE_PORT}..."
export CONSOLE_BRIDGE_MODE
export BRAIN_SERVER_URL
export ONBOARD_LOCATOR_URL
export ONBOARD_PUBLIC_LOCATOR_URL="${ONBOARD_PUBLIC_LOCATOR_URL:-}"
export X2_SPEAK_TEXT_REPLIES
export AUTO_START_LOCALIZATION
export X2_AUTO_LOAD_ACTIVE_MAP
export WEB_CONSOLE_HOST="0.0.0.0"
export WEB_CONSOLE_PORT="${CONSOLE_PORT}"
export PYTHONPATH="${PROJECT_DIR}/services:${PROJECT_DIR}/services/web_console:${PROJECT_DIR}/ros2_ws/src/agibot_x2_hal:${PROJECT_DIR}/ros2_ws/src/tour_guide_fsm:${PYTHONPATH:-}"

setsid python3 -m web_console.flask_app \
  < /dev/null > "${LOG_DIR}/web_console_flask.log" 2>&1 &
WEB_PID=$!
echo "${WEB_PID}" > "${LOG_DIR}/web_console_flask.pid"

echo "[start_x2_onboard] Waiting for ${CONSOLE_URL}/api/status..."
for _ in $(seq 1 30); do
  if python3 -c "
import json, urllib.request
r = urllib.request.urlopen('${CONSOLE_URL}/api/status?probe_brain=true', timeout=3)
d = json.loads(r.read().decode())
assert 'state' in d and 'bridge_mode' in d, d
" >/dev/null 2>&1; then
    echo "[start_x2_onboard] Ready!"
    python3 -c "
import json, urllib.request
d = json.loads(urllib.request.urlopen('${CONSOLE_URL}/api/status?probe_brain=true', timeout=3).read().decode())
print(json.dumps({
  'bridge_mode': d.get('bridge_mode'),
  'brain_link_state': d.get('brain_link_state'),
  'brain_mode': d.get('brain_mode'),
  'enable_locomotion': d.get('enable_locomotion'),
  'enable_gestures': d.get('enable_gestures'),
  'builtin_cloud_disabled': d.get('builtin_cloud_disabled'),
  'battery_pct': d.get('battery_pct'),
  'mc_action': d.get('mc_action'),
}, ensure_ascii=False, indent=2))
"
    if [ -n "${BRAIN_HOST:-}" ] && [ -n "${LAN_IP:-}" ]; then
      curl -sf --max-time 2 -X POST "http://${BRAIN_HOST}:${GATEWAY_PORT:-8090}/api/gateway/register_robot" \
        -H "Content-Type: application/json" \
        -d "{\"robot_ip\":\"${LAN_IP}\",\"port\":${CONSOLE_PORT}}" >/dev/null 2>&1 || true
    fi
    exit 0
  fi
  sleep 1
done

echo "[start_x2_onboard] Web console failed to become ready in time. Recent logs:" >&2
tail -n 30 "${LOG_DIR}/real_x2_ros2.log" "${LOG_DIR}/web_console_flask.log" >&2 || true
exit 1
