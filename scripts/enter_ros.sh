#!/usr/bin/env bash
set -euo pipefail

docker exec -it agibot_x2_tour_guide_humble bash -lc \
  "source /opt/ros/humble/setup.bash && [ -f /home/zzh/workspace/agibot_x2_tour_guide/ros2_ws/install/setup.bash ] && source /home/zzh/workspace/agibot_x2_tour_guide/ros2_ws/install/setup.bash; exec bash"
