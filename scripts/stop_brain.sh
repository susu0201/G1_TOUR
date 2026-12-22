#!/usr/bin/env bash
set -euo pipefail

# Executed on: RTX 5090 D v2 Workstation host
# Stops Route 1 GPU inference, speech, and brain_server processes inside project containers
# while keeping containers running (strictly scoped to tour_guide_brain & agibot_x2_tour_guide_humble).

PATTERNS=(
  "[l]lama-server"
  "[v]llm"
  "[b]rain_server.speech_service"
  "[u]vicorn brain_server.app"
  "[p]ython3 -m vllm"
)

if ! docker ps --format '{{.Names}}' | grep -qx 'tour_guide_brain'; then
  echo "[stop_brain] Container tour_guide_brain is not running; skipping tour_guide_brain cleanup."
else
  echo "[stop_brain] Stopping GPU brain & speech processes inside tour_guide_brain..."
  for pat in "${PATTERNS[@]}"; do
    docker exec tour_guide_brain bash -lc "pkill -TERM -f '${pat}' 2>/dev/null || true" >/dev/null 2>&1 || true
  done

  for _ in $(seq 1 25); do
    if ! docker exec tour_guide_brain bash -lc "pgrep -f '[l]lama-server|[v]llm|[b]rain_server\.speech_service|[u]vicorn brain_server\.app' >/dev/null 2>&1"; then
      break
    fi
    sleep 0.2
  done

  if docker exec tour_guide_brain bash -lc "pgrep -f '[l]lama-server|[v]llm|[b]rain_server\.speech_service|[u]vicorn brain_server\.app' >/dev/null 2>&1"; then
    echo "[stop_brain] Force-killing remaining stubborn processes..."
    for pat in "${PATTERNS[@]}"; do
      docker exec tour_guide_brain bash -lc "pkill -KILL -f '${pat}' 2>/dev/null || true" >/dev/null 2>&1 || true
    done
    sleep 0.5
  fi

  if docker exec tour_guide_brain bash -lc "pgrep -f '[l]lama-server|[v]llm|[b]rain_server\.speech_service|[u]vicorn brain_server\.app' >/dev/null 2>&1"; then
    echo "[stop_brain] ERROR: Some brain processes are still alive inside tour_guide_brain." >&2
    exit 1
  fi
fi

if docker ps --format '{{.Names}}' | grep -qx 'agibot_x2_tour_guide_humble'; then
  if docker exec agibot_x2_tour_guide_humble bash -lc "pgrep -f '[b]rain_server\.vision_detector' >/dev/null 2>&1"; then
    echo "[stop_brain] Stopping YOLOE-26s vision_detector inside agibot_x2_tour_guide_humble..."
    docker exec agibot_x2_tour_guide_humble bash -lc "pkill -TERM -f '[b]rain_server\.vision_detector' 2>/dev/null || true" >/dev/null 2>&1 || true
    sleep 0.5
    docker exec agibot_x2_tour_guide_humble bash -lc "pkill -KILL -f '[b]rain_server\.vision_detector' 2>/dev/null || true" >/dev/null 2>&1 || true
  fi
fi

echo "[stop_brain] All brain/LLM/speech/vision processes stopped (containers kept Up)."
if command -v nvidia-smi >/dev/null 2>&1; then
  VRAM_INFO="$(nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader | head -n1 || true)"
  if [[ -n "${VRAM_INFO}" ]]; then
    echo "[stop_brain] GPU VRAM now: ${VRAM_INFO}"
  fi
fi
