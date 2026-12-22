#!/bin/bash
# Build & manage G1 PC2 lean bridge (runs ON PC2: 192.168.1.50).
set -euo pipefail

DIR="$(cd "$(dirname "$0")" && pwd)"
SDK="${UNITREE_SDK2_DIR:-$HOME/unitree_sdk2_new}"
LIB="$SDK/thirdparty/lib/aarch64"
LOG_DIR="$DIR/logs"
mkdir -p "$LOG_DIR"

build_vel_bridge() {
  echo "[pc2] Compiling g1_pc2_vel_bridge against $SDK ..."
  g++ -std=c++17 -O2 -Wall -Wextra -pthread \
    -isystem "$SDK/include" \
    -isystem "$SDK/thirdparty/include" \
    -isystem "$SDK/thirdparty/include/ddscxx" \
    "$DIR/g1_pc2_vel_bridge.cpp" \
    "$SDK/lib/aarch64/libunitree_sdk2.a" \
    -L"$LIB" -Wl,-rpath,"$LIB" -lddscxx -lddsc -ldl -lrt \
    -o "$DIR/g1_pc2_vel_bridge.new"
  mv "$DIR/g1_pc2_vel_bridge.new" "$DIR/g1_pc2_vel_bridge"
  echo "[pc2] Built: $DIR/g1_pc2_vel_bridge"
}

stop_all() {
  pkill -f "$DIR/g1_pc2_vel_bridge" 2>/dev/null || true
  pkill -f "$DIR/g1_pc2_sensor_stream.py" 2>/dev/null || true
  echo "[pc2] Stopped g1_pc2_vel_bridge & g1_pc2_sensor_stream."
}

start_all() {
  # Stop legacy CPU-spinning mapping agent if running
  sudo -n systemctl stop g1-console-mapping.service 2>/dev/null || true
  stop_all
  if [ ! -x "$DIR/g1_pc2_vel_bridge" ]; then
    build_vel_bridge
  fi
  nohup "$DIR/g1_pc2_vel_bridge" eth0 19520 >"$LOG_DIR/vel_bridge.log" 2>&1 </dev/null &
  nohup bash -lc "source /opt/ros/foxy/setup.bash && python3 '$DIR/g1_pc2_sensor_stream.py' 19521" \
    >"$LOG_DIR/sensor_stream.log" 2>&1 </dev/null &
  sleep 1.5
  status_all
}

status_all() {
  echo "=== PC2 G1 Agent Status ==="
  pgrep -af "g1_pc2_vel_bridge|g1_pc2_sensor_stream" || echo "(not running)"
  echo "--- vel_bridge.log (tail) ---"
  tail -n 5 "$LOG_DIR/vel_bridge.log" 2>/dev/null || true
  echo "--- sensor_stream.log (tail) ---"
  tail -n 5 "$LOG_DIR/sensor_stream.log" 2>/dev/null || true
}

case "${1:-status}" in
  build)  build_vel_bridge ;;
  start)  start_all ;;
  stop)   stop_all ;;
  status) status_all ;;
  *) echo "Usage: $0 {build|start|stop|status}"; exit 2 ;;
esac
