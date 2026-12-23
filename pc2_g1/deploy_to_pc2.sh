#!/bin/bash
# One-click deploy & build of lean G1 PC2 bridge from 5090 -> PC2 (run when G1 is powered on).
set -euo pipefail

PC2_SSH="${PC2_SSH:-pc2}"
SRC_DIR="$(cd "$(dirname "$0")" && pwd)"
REMOTE_DIR="~/g1_tour_pc2"

echo "=== 1. Check PC2 connectivity ($PC2_SSH) ==="
ssh -o ConnectTimeout=5 "$PC2_SSH" "echo 'Connected to PC2:' \$(hostname) \$(ip -4 -br addr show wlan0 | awk '{print \$3}')"

echo "=== 2. Sync lean PC2 scripts to $PC2_SSH:$REMOTE_DIR ==="
ssh "$PC2_SSH" "mkdir -p $REMOTE_DIR"
rsync -av "$SRC_DIR/g1_pc2_vel_bridge.cpp" "$SRC_DIR/g1_list_arm_actions.cpp" "$SRC_DIR/g1_enable_lidar.cpp" "$SRC_DIR/g1_pc2_sensor_stream.py" "$SRC_DIR/g1_pc2_media_bridge.py" "$SRC_DIR/silero_vad.onnx" "$SRC_DIR/run_pc2_agent.sh" "$PC2_SSH:$REMOTE_DIR/"

echo "=== 3. Compile & start on PC2 ==="
ssh "$PC2_SSH" "chmod +x $REMOTE_DIR/run_pc2_agent.sh $REMOTE_DIR/g1_pc2_sensor_stream.py $REMOTE_DIR/g1_pc2_media_bridge.py && $REMOTE_DIR/run_pc2_agent.sh build && $REMOTE_DIR/run_pc2_agent.sh start"
