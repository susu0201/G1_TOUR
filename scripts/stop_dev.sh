#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=lib/x2_common.sh
source "${SCRIPT_DIR}/lib/x2_common.sh"
PROJECT_DIR="$(x2_repo_root)"
# Gracefully stops in-container LLM/speech/MVP/gateway processes, then tears down only this project's containers.
if [[ -x "${PROJECT_DIR}/scripts/serve_web_gateway.sh" ]]; then
  "${PROJECT_DIR}/scripts/serve_web_gateway.sh" stop || true
fi
"${PROJECT_DIR}/scripts/stop_brain.sh" || true
"${PROJECT_DIR}/scripts/stop_mvp_stack.sh" || true
docker compose -f "${PROJECT_DIR}/docker-compose.yml" down
