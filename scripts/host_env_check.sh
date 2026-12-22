#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=lib/x2_common.sh
source "${SCRIPT_DIR}/lib/x2_common.sh"
PROJECT_DIR="$(x2_repo_root)"
cd "${PROJECT_DIR}"

echo "=== [1/6] Workspace & Git ==="
echo "Workspace: $(pwd)"
git status -sb || true

echo "=== [2/6] GPU & Driver ==="
nvidia-smi --query-gpu=name,memory.total,memory.free,driver_version --format=csv,noheader

echo "=== [3/6] Docker & Compose ==="
docker --version
docker compose version

echo "=== [4/6] Project Images & Containers ==="
docker images agibot_x2_tour_guide --format "table {{.Repository}}:{{.Tag}}\t{{.ID}}\t{{.Size}}"
docker ps -a --filter "name=^/agibot_x2_tour_guide_humble$" --filter "name=^/tour_guide_brain$" --format "table {{.Names}}\t{{.Image}}\t{{.Status}}"

echo "=== [5/6] Network Interfaces, Ports & CycloneDDS ==="
LAN_IFACE="$(x2_detect_lan_iface)"
WS_IP="$(x2_detect_workstation_ip)"
echo "Detected LAN iface=${LAN_IFACE}, workstation_ip=${WS_IP}"
ip -br addr | grep -E "^(lo|${LAN_IFACE}|tailscale0)" || ip -br addr
ss -tln | grep -E ':(8090|8091|8100|8110|8115|8120)\b' || echo "All project service ports (8090,8091,8100,8110,8115,8120) currently free."
ls -l "${PROJECT_DIR}/config/cyclonedds.xml" "${PROJECT_DIR}/config/cyclonedds_lan.xml"

echo "=== [6/6] Docker Compose Config Validation ==="
docker compose -f "${PROJECT_DIR}/docker-compose.yml" config --quiet
echo "docker-compose.yml syntax OK."
