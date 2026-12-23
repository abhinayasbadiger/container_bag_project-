#!/usr/bin/env bash
# Launch Gazebo Fortress shipping container simulation world
# Usage: ./scripts/launch_simulation.sh [--headless]

set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd -- "${SCRIPT_DIR}/.." && pwd)"
WORLD_FILE="${PROJECT_DIR}/gazebo/worlds/container_world.sdf"

if ! command -v ign >/dev/null 2>&1; then
  echo "[ERROR] Gazebo Fortress ('ign') not found in PATH."
  exit 1
fi

if [[ ! -f "${WORLD_FILE}" ]]; then
  echo "[ERROR] World file not found: ${WORLD_FILE}"
  exit 1
fi

if [[ "${1:-}" == "--headless" ]]; then
  echo "[INFO] Launching Gazebo Fortress (headless): ${WORLD_FILE}"
  exec ign gazebo -s -r "${WORLD_FILE}"
else
  echo "[INFO] Launching Gazebo Fortress GUI: ${WORLD_FILE}"
  exec ign gazebo -r "${WORLD_FILE}"
fi

