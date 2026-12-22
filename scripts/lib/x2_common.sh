#!/usr/bin/env bash
# Shared helper library for AgiBot X2 Tour Guide host & onboard shell scripts.
# Auto-detects REPO_ROOT (eliminating hardcoded /home/zzh/... paths across scripts).

x2_repo_root() {
  local src="${BASH_SOURCE[0]}"
  local dir
  dir="$(cd "$(dirname "${src}")/../.." && pwd)"
  printf '%s\n' "${dir}"
}

x2_detect_lan_iface() {
  local target_ip="${1:-${ROBOT_IP:-${DEFAULT_STATIC_IP:-192.168.1.200}}}"
  local dev
  dev="$(ip -4 route get "${target_ip}" 2>/dev/null | sed -n 's/.*dev \([^ ]*\).*/\1/p' | head -n1 || true)"
  if [[ -n "${dev}" && "${dev}" != "lo" ]]; then
    printf '%s\n' "${dev}"
    return 0
  fi
  printf '%s\n' "${X2_LAN_IFACE:-enp4s0}"
}

x2_detect_workstation_ip() {
  local target_ip="${1:-${ROBOT_IP:-${DEFAULT_STATIC_IP:-192.168.1.200}}}"
  if [[ -n "${WORKSTATION_IP:-}" ]]; then
    printf '%s\n' "${WORKSTATION_IP}"
    return 0
  fi
  local src_ip
  src_ip="$(ip -4 route get "${target_ip}" 2>/dev/null | sed -n 's/.*src \([0-9.]*\).*/\1/p' | head -n1 || true)"
  printf '%s\n' "${src_ip:-192.168.1.105}"
}

x2_discover_robot_ip() {
  if [[ -n "${ROBOT_IP:-}" ]]; then
    printf '%s\n' "${ROBOT_IP}"
    return 0
  fi
  if [[ -n "${X2_ROBOT_IP:-}" ]]; then
    printf '%s\n' "${X2_ROBOT_IP}"
    return 0
  fi
  local default_ip="${DEFAULT_STATIC_IP:-192.168.1.200}"
  local robot_sn="${ROBOT_SN:-X220026BCZ0866}"
  if ping -c 1 -W 1 "${default_ip}" >/dev/null 2>&1; then
    printf '%s\n' "${default_ip}"
    return 0
  fi
  local found=""
  local lan_iface
  lan_iface="$(x2_detect_lan_iface "${default_ip}")"
  if command -v avahi-browse >/dev/null 2>&1; then
    found="$(avahi-browse -a -r -p -t 2>/dev/null \
      | sed -n "/^=;${lan_iface};IPv4;${robot_sn};/s/.*primary=\([0-9.]*\).*/\1/p" \
      | head -n1 || true)"
  fi
  if [[ -z "${found}" ]] && command -v getent >/dev/null 2>&1; then
    found="$(getent ahostsv4 agi-3.local 2>/dev/null | awk '{print $1; exit}' || true)"
  fi
  printf '%s\n' "${found:-${default_ip}}"
}

x2_source_onboard_env() {
  local repo="${1:-$(x2_repo_root)}"
  set +u
  if [[ -f /agibot/etc/basic_env ]]; then
    # shellcheck disable=SC1091
    source /agibot/etc/basic_env
  fi
  if [[ -f /opt/ros/humble/setup.bash ]]; then
    # shellcheck disable=SC1091
    source /opt/ros/humble/setup.bash
  fi
  if [[ -f "${repo}/ros2_ws/install/setup.bash" ]]; then
    # shellcheck disable=SC1091
    source "${repo}/ros2_ws/install/setup.bash"
  fi
  export AMENT_PREFIX_PATH="/agibot/software/common:/agibot/software/orbbec_camera/orbbec_camera_msgs:${AMENT_PREFIX_PATH:-}"
  export PYTHONPATH="/agibot/software/common/local/lib/python3.10/dist-packages:${PYTHONPATH:-}"
  export LD_LIBRARY_PATH="/agibot/software/common/lib:${LD_LIBRARY_PATH:-}"
  set -u
}
