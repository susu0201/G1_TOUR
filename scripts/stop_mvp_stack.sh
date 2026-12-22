#!/usr/bin/env bash
set -euo pipefail

# Executed on: Workstation host
# Stops isolated Mock MVP ROS 2 FSM/HAL nodes and Flask web_console strictly inside
# project container agibot_x2_tour_guide_humble (and optionally brain_server with --with-brain).

WITH_BRAIN=0
if [[ "${1:-}" == "--with-brain" ]]; then
  WITH_BRAIN=1
fi

if ! docker ps --filter "name=^/agibot_x2_tour_guide_humble$" --format '{{.Names}}' | grep -qx 'agibot_x2_tour_guide_humble'; then
  echo "[stop_mvp_stack] Container agibot_x2_tour_guide_humble is not running; nothing to stop."
else
  PATTERNS=(
    "[w]eb_console.flask_app"
    "[t]our_guide_bringup"
    "[t]our_guide_fsm"
    "[a]gibot_x2_hal"
  )

  echo "[stop_mvp_stack] Stopping Mock MVP ROS 2 & web_console processes inside agibot_x2_tour_guide_humble..."
  for pat in "${PATTERNS[@]}"; do
    docker exec agibot_x2_tour_guide_humble bash -lc "pkill -INT -f '${pat}' 2>/dev/null || true"
  done

  for _ in $(seq 1 20); do
    if ! docker exec agibot_x2_tour_guide_humble bash -lc "pgrep -f '[w]eb_console\.flask_app|[t]our_guide_bringup|[t]our_guide_fsm|[a]gibot_x2_hal' >/dev/null 2>&1"; then
      break
    fi
    sleep 0.2
  done

  if docker exec agibot_x2_tour_guide_humble bash -lc "pgrep -f '[w]eb_console\.flask_app|[t]our_guide_bringup|[t]our_guide_fsm|[a]gibot_x2_hal' >/dev/null 2>&1"; then
    echo "[stop_mvp_stack] Force-killing remaining Mock MVP processes..."
    for pat in "${PATTERNS[@]}"; do
      docker exec agibot_x2_tour_guide_humble bash -lc "pkill -KILL -f '${pat}' 2>/dev/null || true"
    done
    sleep 0.3
  fi
fi

if [[ "${WITH_BRAIN}" -eq 1 ]] && docker ps --filter "name=^/tour_guide_brain$" --format '{{.Names}}' | grep -qx 'tour_guide_brain'; then
  docker exec tour_guide_brain bash -lc "pkill -TERM -f '[u]vicorn brain_server.app' 2>/dev/null || true"
fi

echo "[stop_mvp_stack] Mock MVP stack stopped (containers kept Up)."
