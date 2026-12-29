#!/bin/bash
# Build & manage G1 PC2 lean bridge (runs ON PC2: 192.168.1.50).
set -euo pipefail

DIR="$(cd "$(dirname "$0")" && pwd)"
SDK="${UNITREE_SDK2_DIR:-$HOME/unitree_sdk2_new}"
LIB="$SDK/thirdparty/lib/aarch64"
LOG_DIR="$DIR/logs"
mkdir -p "$LOG_DIR"

compile_sdk_bin() {
  local name="$1"
  echo "[pc2] Compiling ${name} against $SDK ..."
  g++ -std=c++17 -O2 -Wall -Wextra -pthread \
    -isystem "$SDK/include" \
    -isystem "$SDK/thirdparty/include" \
    -isystem "$SDK/thirdparty/include/ddscxx" \
    "$DIR/${name}.cpp" \
    "$SDK/lib/aarch64/libunitree_sdk2.a" \
    -L"$LIB" -Wl,-rpath,"$LIB" -lddscxx -lddsc -ldl -lrt \
    -o "$DIR/${name}.new"
  mv "$DIR/${name}.new" "$DIR/${name}"
  echo "[pc2] Built: $DIR/${name}"
}

build_all() {
  compile_sdk_bin g1_pc2_vel_bridge
  [ -f "$DIR/g1_list_arm_actions.cpp" ] && compile_sdk_bin g1_list_arm_actions
  [ -f "$DIR/g1_enable_lidar.cpp" ] && compile_sdk_bin g1_enable_lidar
}

stop_all() {
  pkill -f '[g]1_pc2_vel_bridge' 2>/dev/null || true
  pkill -f '[g]1_pc2_sensor_stream\.py' 2>/dev/null || true
  pkill -f '[g]1_pc2_media_bridge\.py' 2>/dev/null || true
  echo "[pc2] Stopped g1_pc2_vel_bridge, g1_pc2_sensor_stream & g1_pc2_media_bridge."
}

start_all() {
  sudo -n systemctl stop g1-console-mapping.service g1-console-audio.service 2>/dev/null || true
  systemctl --user stop g1-console-mapping.service g1-console-audio.service 2>/dev/null || true
  sudo -n systemctl stop lab-guide-agent.service g1-lab-guide.service 2>/dev/null || true
  systemctl --user stop lab-guide-agent.service g1-lab-guide.service 2>/dev/null || true
  pkill -f "/home/unitree/lab_guide/mapping/mapping_agent.py" 2>/dev/null || true
  pkill -f "/home/unitree/lab_guide/agent.py" 2>/dev/null || true
  pkill -f "/home/unitree/lab_guide/audio_bridge" 2>/dev/null || true
  stop_all
  sleep 0.8
  if [ ! -x "$DIR/g1_pc2_vel_bridge" ] || [ "$DIR/g1_pc2_vel_bridge.cpp" -nt "$DIR/g1_pc2_vel_bridge" ] || [ ! -x "$DIR/g1_enable_lidar" ] || [ "$DIR/g1_enable_lidar.cpp" -nt "$DIR/g1_enable_lidar" ]; then
    build_all
  fi
  if [ -x "$DIR/g1_enable_lidar" ]; then
    "$DIR/g1_enable_lidar" eth0 || true
  fi
  nohup "$DIR/g1_pc2_vel_bridge" eth0 19520 >"$LOG_DIR/vel_bridge.log" 2>&1 </dev/null &
  nohup bash -lc "
    set +u
    source /opt/ros/foxy/setup.bash
    [ -f \"\$HOME/cyclonedds_ws/install/setup.bash\" ] && source \"\$HOME/cyclonedds_ws/install/setup.bash\"
    export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp
    export CYCLONEDDS_URI=\"file://\$HOME/cyclonedds_ws/cyclonedds.xml\"
    export LD_LIBRARY_PATH=\"/usr/local/lib:\${LD_LIBRARY_PATH:-}\"
    exec python3 -u '$DIR/g1_pc2_sensor_stream.py' 19521
  " >"$LOG_DIR/sensor_stream.log" 2>&1 </dev/null &
  CONSOLE_URL="${CONSOLE_URL:-http://192.168.1.107:8090}"
  G1_MIC_ENABLED="${G1_MIC_ENABLED:-1}"
  nohup env G1_MIC_ENABLED="$G1_MIC_ENABLED" python3 -u "$DIR/g1_pc2_media_bridge.py" "$CONSOLE_URL" 19522 >"$LOG_DIR/media_bridge.log" 2>&1 </dev/null &
  sleep 2.0
  status_all
}

status_all() {
  echo "=== PC2 G1 Agent Status ==="
  pgrep -af "g1_pc2_vel_bridge|g1_pc2_sensor_stream|g1_pc2_media_bridge" || echo "(not running)"
  echo "--- vel_bridge.log (tail) ---"
  tail -n 5 "$LOG_DIR/vel_bridge.log" 2>/dev/null || true
  echo "--- sensor_stream.log (tail) ---"
  tail -n 5 "$LOG_DIR/sensor_stream.log" 2>/dev/null || true
  echo "--- media_bridge.log (tail) ---"
  tail -n 8 "$LOG_DIR/media_bridge.log" 2>/dev/null || true
}

case "${1:-status}" in
  build)  build_all ;;
  start)  start_all ;;
  stop)   stop_all ;;
  status) status_all ;;
  *) echo "Usage: $0 {build|start|stop|status}"; exit 2 ;;
esac
