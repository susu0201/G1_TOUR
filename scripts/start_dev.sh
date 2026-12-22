#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=lib/x2_common.sh
source "${SCRIPT_DIR}/lib/x2_common.sh"
PROJECT_DIR="$(x2_repo_root)"
cd "${PROJECT_DIR}"

MODE="default"
for arg in "$@"; do
  case "${arg}" in
    --build)
      MODE="build"
      ;;
    -h|--help)
      echo "Usage: $0 [--build]"
      echo "  --build     Build project images (agibot_x2_tour_guide:humble-dev & brain-gpu) before starting."
      exit 0
      ;;
    *)
      echo "Unknown option: ${arg}" >&2
      exit 1
      ;;
  esac
done

if [[ "${MODE}" == "build" ]]; then
  docker compose -f "${PROJECT_DIR}/docker-compose.yml" up -d --build
else
  docker compose -f "${PROJECT_DIR}/docker-compose.yml" up -d
fi

echo "Project containers status:"
docker compose -f "${PROJECT_DIR}/docker-compose.yml" ps
