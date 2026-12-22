#!/usr/bin/env bash
set -euo pipefail

# Executed on: [工作站宿主机]
# Starts the read-only YOLOE-26s open-vocabulary detection microservice (:8120)
# inside agibot_x2_tour_guide_humble.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=lib/x2_common.sh
source "${SCRIPT_DIR}/lib/x2_common.sh"
PROJECT_DIR="$(x2_repo_root)"
LOG_DIR="${PROJECT_DIR}/logs/route1"
DETECTOR_PORT="${VISION_DETECTOR_PORT:-8120}"
mkdir -p "${LOG_DIR}"

if ! docker ps --format '{{.Names}}' | grep -qx 'agibot_x2_tour_guide_humble'; then
  echo "[vision_detector] Container agibot_x2_tour_guide_humble is not running; starting containers..."
  "${PROJECT_DIR}/scripts/start_dev.sh"
fi

echo "[vision_detector] Stopping any previous :${DETECTOR_PORT} detector process..."
docker exec agibot_x2_tour_guide_humble bash -lc \
  "pkill -TERM -f '[b]rain_server\.vision_detector' 2>/dev/null || true" >/dev/null 2>&1 || true
sleep 1

echo "[vision_detector] Starting YOLOE-26s + MobileCLIP2 detector on 0.0.0.0:${DETECTOR_PORT}..."
docker exec -d agibot_x2_tour_guide_humble bash -lc \
  "cd ${PROJECT_DIR} && \
   YOLO_OFFLINE=true \
   YOLO_AUTOINSTALL=false \
   YOLO_CONFIG_DIR=/tmp/ultralytics_cfg \
   PYTHONPATH=${PROJECT_DIR}/services/brain_server \
   exec python3 -m uvicorn brain_server.vision_detector:app --host 0.0.0.0 --port ${DETECTOR_PORT} > ${LOG_DIR}/vision_detector.log 2>&1"

for _ in $(seq 1 60); do
  if python3 -c "
import json, urllib.request
r = urllib.request.urlopen('http://127.0.0.1:${DETECTOR_PORT}/health', timeout=2)
d = json.loads(r.read().decode())
assert d.get('ready'), d
" >/dev/null 2>&1; then
    echo "[vision_detector] Ready on :${DETECTOR_PORT}!"
    python3 -c "
import urllib.request
opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
print(opener.open('http://127.0.0.1:${DETECTOR_PORT}/health', timeout=2).read().decode())
"
    exit 0
  fi
  sleep 1
done

echo "[vision_detector] Timed out waiting for :${DETECTOR_PORT}/health. Tail log:" >&2
tail -n 30 "${LOG_DIR}/vision_detector.log" >&2 || true
exit 1
