#!/usr/bin/env bash
set -euo pipefail

# Unified RTX 5090 D v2 workstation CLI for AgiBot Lingxi X2 Ultra & local simulation.
# Always run on: [工作站宿主机]

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=lib/x2_common.sh
source "${SCRIPT_DIR}/lib/x2_common.sh"
PROJECT_DIR="$(x2_repo_root)"

ROBOT_USER="${ROBOT_USER:-run}"
ROBOT_SN="${ROBOT_SN:-X220026BCZ0866}"
DEFAULT_STATIC_IP="${DEFAULT_STATIC_IP:-192.168.1.200}"
ROBOT_IP="${ROBOT_IP:-}"
REMOTE_DIR="${REMOTE_DIR:-/home/${ROBOT_USER}/agibot_x2_tour_guide}"
BRAIN_PORT="${BRAIN_PORT:-8100}"
BRAIN_IP="${BRAIN_IP:-}"

usage() {
  cat <<'EOF'
Usage: ./scripts/x2.sh <command> [args...]   (run on [工作站宿主机])

Real-robot workflow (default robot IP: 192.168.1.200):
  start         Start workstation containers + Bonsai-27B brain + X2 Ultra onboard stack + Web Gateway (:8090)
  web-reload [--build]
                Reload workstation Web Gateway (:8090); pass --build to recompile frontend static assets first
  stop-robot    Stop robot onboard guide stack only & restore AimDK run_mode='normal'
  stop-brain    Stop workstation LLM/speech/vision processes & free VRAM (keep containers running)
  stop-gateway  Stop workstation Web Console Gateway
  stop-all      Stop robot onboard stack (if online), workstation gateway/brain/sim processes, and project containers
  deploy        Rsync code & rebuild ARM64 ROS 2 packages on X2 Ultra (never auto-syncs maps)
  sync-maps [--bidirectional]
                Pull map library from X2 Ultra to workstation (pass --bidirectional to also push)
  builtin-voice <on|off|status> [--force] [--json]
                Switch/reload X2 built-in voice on soc2 (normal <-> only_voice) without touching MC
  mark-poi <id> Capture robot live SLAM pose & save (x, y, yaw) to floor_scene_graph.yaml (--list to view IDs)
  status        Show project containers, brain health, VRAM, and robot onboard status
  ssh [cmd...]  SSH into X2 Ultra as run@<robot_ip> (interactive or run command)
  rviz          Open robot-side RViz2 forwarded to workstation desktop (ssh -XY)

Local simulation workflow (no robot required):
  sim-start     Start workstation containers + Bonsai-27B brain + Mock MVP ROS 2 & Flask (:8090)
  sim-stop      Stop Mock MVP ROS 2/web processes & workstation brain processes
EOF
}

resolve_robot_ip() {
  x2_discover_robot_ip
}

resolve_brain_ip() {
  local target_ip="$1"
  if [[ -n "${BRAIN_IP}" ]]; then
    echo "${BRAIN_IP}"
    return 0
  fi
  x2_detect_workstation_ip "${target_ip}"
}

brain_is_live() {
  python3 -c "
import json, urllib.request
d = json.loads(urllib.request.urlopen('http://127.0.0.1:${BRAIN_PORT}/health', timeout=2).read().decode())
assert d.get('healthy') and d.get('mode') == 'live_gpu_inference'
vd = json.loads(urllib.request.urlopen('http://127.0.0.1:${VISION_DETECTOR_PORT:-8120}/health', timeout=2).read().decode())
assert vd.get('ready', False)
" >/dev/null 2>&1
}

ensure_brain_up() {
  "${SCRIPT_DIR}/start_dev.sh"
  if brain_is_live; then
    echo "[x2] Workstation Brain (:${BRAIN_PORT}) and Vision Detector (:${VISION_DETECTOR_PORT:-8120}) already healthy."
  else
    ENABLE_WEB_GATEWAY="${ENABLE_WEB_GATEWAY:-0}" "${SCRIPT_DIR}/serve_route1_bonsai.sh" --mode nothink
  fi
}

sync_maps_with_robot() {
  local rip="$1"
  local mode="${2:-pull-only}"
  local active_scene="floor_18f"
  if [[ -f "${PROJECT_DIR}/config/active_scene.yaml" ]]; then
    local parsed_scene
    parsed_scene="$(sed -n "s/^[[:space:]]*active_scene_id:[[:space:]]*['\"]\\{0,1\\}\\([A-Za-z0-9._-]\\+\\).*/\\1/p" "${PROJECT_DIR}/config/active_scene.yaml" | head -n1)"
    if [[ -n "${parsed_scene}" ]]; then
      active_scene="${parsed_scene}"
    fi
  fi
  local local_maps="${PROJECT_DIR}/config/scenes/${active_scene}/maps"
  local remote_maps="${REMOTE_DIR}/config/scenes/${active_scene}/maps"
  mkdir -p "${local_maps}"
  if ! ssh -o BatchMode=yes -o ConnectTimeout=3 "${ROBOT_USER}@${rip}" "mkdir -p '${remote_maps}'" >/dev/null 2>&1; then
    echo "[x2] sync-maps: robot ${rip} unreachable; keeping workstation local maps."
    return 0
  fi
  rsync -av --update --exclude='.*' "${ROBOT_USER}@${rip}:${remote_maps}/" "${local_maps}/" || true
  if [[ "${mode}" == "--bidirectional" ]]; then
    rsync -av --update --exclude='.*' "${local_maps}/" "${ROBOT_USER}@${rip}:${remote_maps}/" || true
    echo "[x2] sync-maps complete (${local_maps} <-> ${rip}:${remote_maps})."
  else
    echo "[x2] sync-maps pull-only complete (${rip}:${remote_maps} -> ${local_maps}). Pass --bidirectional to also push."
  fi
}

CMD="${1:-}"
if [[ -z "${CMD}" || "${CMD}" == "-h" || "${CMD}" == "--help" ]]; then
  usage
  exit 0
fi
shift

case "${CMD}" in
  start)
    # Pre-check gateway port BEFORE launching onboard stack over SSH to fail fast on conflicts.
    if ! python3 - "${GATEWAY_PORT:-8090}" <<'PY'
import json, socket, sys, urllib.request
port = int(sys.argv[1])
listening = False
for fam, addr in ((socket.AF_INET, ("127.0.0.1", port)), (socket.AF_INET6, ("::1", port))):
    try:
        with socket.socket(fam, socket.SOCK_STREAM) as s:
            s.settimeout(0.4)
            if s.connect_ex(addr) == 0:
                listening = True
                break
    except OSError:
        pass
if not listening:
    sys.exit(0)
try:
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    d = json.loads(opener.open(f"http://127.0.0.1:{port}/api/gateway/info", timeout=1.5).read().decode())
    if d.get("gateway_mode") == "server_proxy" and d.get("service") == "agibot_web_gateway":
        sys.exit(0)
except Exception:
    pass
sys.exit(1)
PY
    then
      echo "[x2] ERROR: Gateway port ${GATEWAY_PORT:-8090} is already occupied by another process. Aborting before starting onboard stack." >&2
      exit 1
    fi
    RIP="$(resolve_robot_ip)"
    BIP="$(resolve_brain_ip "${RIP}")"
    ENABLE_WEB_GATEWAY=0 ensure_brain_up
    echo "[x2] Starting onboard stack on ${ROBOT_USER}@${RIP} (brain=http://${BIP}:${BRAIN_PORT})..."
    REMOTE_ENV="BRAIN_SERVER_URL=http://${BIP}:${BRAIN_PORT} X2_AUDIO_WORKSTATION_IP=${BIP} WORKSTATION_IP=${BIP}"
    REMOTE_ENV="${REMOTE_ENV} ENABLE_LOCOMOTION=${ENABLE_LOCOMOTION:-false}"
    REMOTE_ENV="${REMOTE_ENV} ENABLE_GESTURES=${ENABLE_GESTURES:-false}"
    REMOTE_ENV="${REMOTE_ENV} DISABLE_BUILTIN_CLOUD=${DISABLE_BUILTIN_CLOUD:-true}"
    REMOTE_ENV="${REMOTE_ENV} PREFER_OFFICIAL_NAV=${PREFER_OFFICIAL_NAV:-true}"
    REMOTE_ENV="${REMOTE_ENV} X2_SPEAK_TEXT_REPLIES=${X2_SPEAK_TEXT_REPLIES:-1}"
    if [[ -n "${CONSOLE_PORT:-}" ]]; then
      REMOTE_ENV="${REMOTE_ENV} CONSOLE_PORT=${CONSOLE_PORT}"
    fi
    ssh -o BatchMode=yes -o ConnectTimeout=5 "${ROBOT_USER}@${RIP}" \
      "${REMOTE_ENV} ${REMOTE_DIR}/scripts/start_x2_onboard.sh"
    ROBOT_CONSOLE_URL="http://${RIP}:${CONSOLE_PORT:-8090}" WORKSTATION_IP="${BIP}" X2_AUDIO_WORKSTATION_IP="${BIP}" "${SCRIPT_DIR}/serve_web_gateway.sh" start
    echo "[x2] Web Console (工作站服务器转发): http://${BIP}:${GATEWAY_PORT:-8090}  (代理 -> 机载 ${RIP}:${CONSOLE_PORT:-8090})"
    ;;
  web-reload)
    if [[ "${1:-}" == "--build" ]]; then
      NODE_BIN="${NODE_BIN:-}"
      if [[ -z "${NODE_BIN}" || ! -x "${NODE_BIN}" ]]; then
        NODE_BIN="$(command -v node || true)"
      fi
      if [[ -z "${NODE_BIN}" || ! -x "${NODE_BIN}" ]]; then
        echo "[x2] ERROR: node binary not found for --build (set NODE_BIN or install nodejs + npm ci in frontend/)" >&2
        exit 1
      fi
      if [[ ! -d "${PROJECT_DIR}/services/web_console/frontend/node_modules" ]]; then
        echo "[x2] ERROR: frontend/node_modules not installed; run npm ci inside services/web_console/frontend/ first" >&2
        exit 1
      fi
      (
        cd "${PROJECT_DIR}/services/web_console/frontend" &&
        "${NODE_BIN}" ./node_modules/typescript/bin/tsc --noEmit &&
        VITE_BASE_PATH=/static/ "${NODE_BIN}" ./node_modules/vite/bin/vite.js build &&
        rm -rf ../web_console/static/assets &&
        cp -a dist/. ../web_console/static/
      )
    fi
    "${SCRIPT_DIR}/serve_web_gateway.sh" restart
    echo "[x2] Workstation Web Gateway reloaded; refresh browser to load latest UI."
    ;;
  stop-gateway)
    "${SCRIPT_DIR}/serve_web_gateway.sh" stop
    ;;
  stop-robot)
    RIP="$(resolve_robot_ip)"
    echo "[x2] Stopping onboard tour_guide stack on ${ROBOT_USER}@${RIP}..."
    ssh -o BatchMode=yes -o ConnectTimeout=5 "${ROBOT_USER}@${RIP}" "${REMOTE_DIR}/scripts/stop_x2_onboard.sh"
    ;;
  stop-brain)
    "${SCRIPT_DIR}/stop_brain.sh"
    ;;
  stop-all)
    RIP="$(resolve_robot_ip)"
    if ssh -o BatchMode=yes -o ConnectTimeout=2 "${ROBOT_USER}@${RIP}" "true" >/dev/null 2>&1; then
      ssh -o BatchMode=yes "${ROBOT_USER}@${RIP}" "${REMOTE_DIR}/scripts/stop_x2_onboard.sh" || true
    else
      echo "[x2] Robot ${RIP} unreachable/offline; skipping remote stop."
    fi
    "${SCRIPT_DIR}/serve_web_gateway.sh" stop || true
    "${SCRIPT_DIR}/stop_dev.sh"
    ;;
  deploy)
    RIP="$(resolve_robot_ip)"
    "${SCRIPT_DIR}/deploy_to_x2.sh" --preserve-poi --robot-ip "${RIP}" "$@"
    ;;
  sync-maps)
    RIP="$(resolve_robot_ip)"
    sync_maps_with_robot "${RIP}" "${1:-pull-only}"
    ;;
  sync-scene)
    OVERWRITE_LOCAL=0
    if [[ "${1:-}" == "--overwrite-local" ]]; then
      OVERWRITE_LOCAL=1
      shift
    fi
    RIP="$(resolve_robot_ip)"
    ACTIVE_SCENE="floor_18f"
    if [[ -f "${PROJECT_DIR}/config/active_scene.yaml" ]]; then
      PARSED_S="$(sed -n "s/^[[:space:]]*active_scene_id:[[:space:]]*['\"]\\{0,1\\}\\([A-Za-z0-9._-]\\+\\).*/\\1/p" "${PROJECT_DIR}/config/active_scene.yaml" | head -n1)"
      [[ -n "${PARSED_S}" ]] && ACTIVE_SCENE="${PARSED_S}"
    fi
    if [[ "${OVERWRITE_LOCAL}" -ne 1 ]]; then
      echo "[x2] ERROR: sync-scene refuses to overwrite local production scene (${ACTIVE_SCENE}) by default." >&2
      echo "[x2] Use 'sync-maps' for pull-only map inspection, or pass '--overwrite-local' explicitly (creates timestamped backup)." >&2
      exit 1
    fi
    sync_maps_with_robot "${RIP}"
    if ssh -o BatchMode=yes -o ConnectTimeout=3 "${ROBOT_USER}@${RIP}" "test -f '${REMOTE_DIR}/config/scenes/${ACTIVE_SCENE}/scene.yaml'" >/dev/null 2>&1; then
      LOCAL_SCENE_FILE="${PROJECT_DIR}/config/scenes/${ACTIVE_SCENE}/scene.yaml"
      mkdir -p "${PROJECT_DIR}/config/scenes/${ACTIVE_SCENE}"
      if [[ -f "${LOCAL_SCENE_FILE}" ]]; then
        cp -a "${LOCAL_SCENE_FILE}" "${LOCAL_SCENE_FILE}.bak.$(date +%Y%m%d_%H%M%S)"
      fi
      rsync -av --update "${ROBOT_USER}@${RIP}:${REMOTE_DIR}/config/scenes/${ACTIVE_SCENE}/scene.yaml" "${LOCAL_SCENE_FILE}" || true
      rsync -av --update "${ROBOT_USER}@${RIP}:${REMOTE_DIR}/data/knowledge_base/parsed/" "${PROJECT_DIR}/data/knowledge_base/parsed/" || true
      echo "[x2] sync-scene complete (${ACTIVE_SCENE} <- ${RIP})."
    fi
    ;;
  builtin-voice)
    if [[ $# -eq 0 ]]; then
      echo "Usage: $0 builtin-voice <on|off|status> [--force] [--json]" >&2
      exit 2
    fi
    ACTION="$1"
    shift
    case "${ACTION}" in
      on|off|status) ;;
      *)
        echo "Invalid builtin-voice action '${ACTION}'. Must be on, off, or status." >&2
        exit 2
        ;;
    esac
    RIP="$(resolve_robot_ip)"
    ssh -o BatchMode=yes -o ConnectTimeout=5 "${ROBOT_USER}@${RIP}" bash -s -- "${REMOTE_DIR}" "${ACTION}" "$@" <<'EOF'
set -eo pipefail
REMOTE_DIR="$1"
ACTION="$2"
shift 2
set +u
source /agibot/etc/basic_env
source /opt/ros/humble/setup.bash
export AMENT_PREFIX_PATH="/agibot/software/common:/agibot/software/orbbec_camera/orbbec_camera_msgs:${AMENT_PREFIX_PATH:-}"
export PYTHONPATH="/agibot/software/common/local/lib/python3.10/dist-packages:${PYTHONPATH:-}"
export LD_LIBRARY_PATH="/agibot/software/common/lib:${LD_LIBRARY_PATH:-}"
set -u
exec python3 "${REMOTE_DIR}/scripts/x2_builtin_voice.py" "${ACTION}" "$@"
EOF
    ;;
  mark-poi)
    if [[ $# -eq 0 ]]; then
      echo "Usage: $0 mark-poi <poi_id|--list> [--dry-run] [--topic /slam/localization/odometry] [--timeout 5]" >&2
      exit 2
    fi
    if [[ "$1" == "--list" || "$1" == "-l" ]]; then
      python3 "${SCRIPT_DIR}/update_poi.py" --list
      exit 0
    fi
    POI_ID="$1"
    shift
    DRY_RUN_ARGS=()
    ODOM_TOPIC="/slam/localization/odometry"
    ODOM_TIMEOUT="5.0"
    while [[ $# -gt 0 ]]; do
      case "$1" in
        --dry-run)
          DRY_RUN_ARGS+=(--dry-run)
          shift
          ;;
        --topic)
          ODOM_TOPIC="${2:-}"
          shift 2
          ;;
        --timeout)
          ODOM_TIMEOUT="${2:-5.0}"
          shift 2
          ;;
        *)
          echo "Unknown option for mark-poi: $1" >&2
          exit 2
          ;;
      esac
    done
    python3 "${SCRIPT_DIR}/update_poi.py" --poi "${POI_ID}" --validate-only >/dev/null
    RIP="$(resolve_robot_ip)"
    echo "[x2] Reading live pose from ${ROBOT_USER}@${RIP} (${ODOM_TOPIC}, timeout=${ODOM_TIMEOUT}s)..."
    POSE_LINE="$(ssh -o BatchMode=yes -o ConnectTimeout=5 "${ROBOT_USER}@${RIP}" bash -s -- "${ODOM_TOPIC}" "${ODOM_TIMEOUT}" <<'EOF'
set -eo pipefail
ODOM_TOPIC="$1"
ODOM_TIMEOUT="$2"
set +u
source /agibot/etc/basic_env
source /opt/ros/humble/setup.bash
export AMENT_PREFIX_PATH="/agibot/software/common:/agibot/software/orbbec_camera/orbbec_camera_msgs:${AMENT_PREFIX_PATH:-}"
export PYTHONPATH="/agibot/software/common/local/lib/python3.10/dist-packages:${PYTHONPATH:-}"
export LD_LIBRARY_PATH="/agibot/software/common/lib:${LD_LIBRARY_PATH:-}"
set -u
python3 - "${ODOM_TOPIC}" "${ODOM_TIMEOUT}" <<'PY'
import math, sys, time
import rclpy
from nav_msgs.msg import Odometry
from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy

topic = sys.argv[1]
timeout_s = float(sys.argv[2])
got = {}

rclpy.init()
node = rclpy.create_node("tour_guide_mark_poi_probe")
qos = QoSProfile(
    reliability=ReliabilityPolicy.BEST_EFFORT,
    durability=DurabilityPolicy.VOLATILE,
    history=HistoryPolicy.KEEP_LAST,
    depth=1,
)

def cb(msg):
    p = msg.pose.pose.position
    q = msg.pose.pose.orientation
    siny_cosp = 2.0 * (q.w * q.z + q.x * q.y)
    cosy_cosp = 1.0 - 2.0 * (q.y * q.y + q.z * q.z)
    yaw = math.atan2(siny_cosp, cosy_cosp)
    got["pose"] = (float(p.x), float(p.y), round(yaw, 4))

sub = node.create_subscription(Odometry, topic, cb, qos)
deadline = time.monotonic() + timeout_s
try:
    while "pose" not in got and time.monotonic() < deadline:
        rclpy.spin_once(node, timeout_sec=0.1)
finally:
    node.destroy_subscription(sub)
    node.destroy_node()
    rclpy.shutdown()

if "pose" not in got:
    sys.stderr.write(f"ERROR: No message received on {topic} within {timeout_s}s.\n")
    sys.exit(3)

x, y, yaw = got["pose"]
print(f"{x:.4f} {y:.4f} {yaw:.4f}")
PY
EOF
)" || {
      echo "[x2] 采点失败：未读到 ${ODOM_TOPIC} 位姿（请确认已完成 18 层建图并加载地图开启重定位）。floor_scene_graph.yaml 未改动。" >&2
      exit 1
    }
    read -r POS_X POS_Y POS_YAW <<< "${POSE_LINE}"
    python3 "${SCRIPT_DIR}/update_poi.py" \
      --poi "${POI_ID}" \
      --x "${POS_X}" \
      --y "${POS_Y}" \
      --yaw "${POS_YAW}" \
      "${DRY_RUN_ARGS[@]}"
    if [[ "${#DRY_RUN_ARGS[@]}" -eq 0 ]]; then
      echo "[x2] 下一步：全部点位采完后请运行 ./scripts/x2.sh deploy 将最新坐标同步到真机。"
    fi
    ;;
  status)
    RIP="$(resolve_robot_ip)"
    echo "=== Project Containers ==="
    docker ps -a --filter 'name=^/agibot_x2_tour_guide_humble$' --filter 'name=^/tour_guide_brain$' --format "table {{.Names}}\t{{.Status}}"
    if command -v nvidia-smi >/dev/null 2>&1; then
      echo "=== Workstation GPU VRAM ==="
      nvidia-smi --query-gpu=name,memory.used,memory.total,memory.free --format=csv,noheader | head -n1
    fi
    echo "=== Workstation Brain Health (:${BRAIN_PORT}) ==="
    curl -sf --max-time 2 "http://127.0.0.1:${BRAIN_PORT}/health" && echo "" || echo "(not running)"
    echo "=== Workstation Vision Detector (:${VISION_DETECTOR_PORT:-8120}) ==="
    curl -sf --max-time 2 "http://127.0.0.1:${VISION_DETECTOR_PORT:-8120}/health" && echo "" || echo "(not running)"
    echo "=== Workstation Web Gateway (:${GATEWAY_PORT:-8090}) ==="
    curl -sf --max-time 2 "http://127.0.0.1:${GATEWAY_PORT:-8090}/api/gateway/info" && echo "" || echo "(not running)"
    echo "=== Robot (${RIP}) ==="
    if ping -c 1 -W 1 "${RIP}" >/dev/null 2>&1; then
      echo "ICMP ping ${RIP}: OK"
    else
      echo "ICMP ping ${RIP}: no reply (probing HTTP/SSH directly)"
    fi
    if curl -sf --max-time 2 "http://${RIP}:${CONSOLE_PORT:-8090}/api/status?probe_brain=true"; then
      echo ""
    else
      echo "(onboard console :${CONSOLE_PORT:-8090} unreachable/not started)"
      if ssh -o BatchMode=yes -o ConnectTimeout=2 "${ROBOT_USER}@${RIP}" "true" >/dev/null 2>&1; then
        echo "SSH ${ROBOT_USER}@${RIP}: OK (onboard stack stopped)"
      else
        echo "SSH ${ROBOT_USER}@${RIP}: UNREACHABLE"
      fi
    fi
    ;;
  ssh)
    RIP="$(resolve_robot_ip)"
    if [[ $# -gt 0 ]]; then
      ssh -o BatchMode=yes "${ROBOT_USER}@${RIP}" "$@"
    else
      ssh "${ROBOT_USER}@${RIP}"
    fi
    ;;
  rviz)
    RIP="$(resolve_robot_ip)"
    echo "[x2] Launching robot-side rviz2 over SSH X11 forwarding (${ROBOT_USER}@${RIP})..."
    ssh -XY "${ROBOT_USER}@${RIP}" bash -c "
set +u
source /agibot/etc/basic_env
source /opt/ros/humble/setup.bash
export AMENT_PREFIX_PATH=\"/agibot/software/common:\${AMENT_PREFIX_PATH:-}\"
export PYTHONPATH=\"/agibot/software/common/local/lib/python3.10/dist-packages:\${PYTHONPATH:-}\"
export LD_LIBRARY_PATH=\"/agibot/software/common/lib:\${LD_LIBRARY_PATH:-}\"
exec rviz2
"
    ;;
  sim-start)
    ENABLE_WEB_GATEWAY=0 ensure_brain_up
    "${SCRIPT_DIR}/start_mvp_stack.sh" --keep-brain
    ;;
  sim-stop)
    "${SCRIPT_DIR}/stop_mvp_stack.sh"
    "${SCRIPT_DIR}/stop_brain.sh"
    ;;
  *)
    echo "Unknown command: ${CMD}" >&2
    usage
    exit 1
    ;;
esac
