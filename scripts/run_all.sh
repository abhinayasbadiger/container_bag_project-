#!/usr/bin/env bash
# One-command launcher for Gazebo Fortress + ROS 2 bridge + YOLOv8n-Seg dashboard
# Usage: ./scripts/run_all.sh [--headless]

set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
exec "${SCRIPT_DIR}/run_project.sh" "$@"

