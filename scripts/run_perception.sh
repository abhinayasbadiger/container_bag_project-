#!/usr/bin/env bash
# Launch ROS 2 camera bridge + custom YOLOv8n-Seg perception node
# Usage: ./scripts/run_perception.sh [--headless] [--device auto|cpu|xpu]

set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd -- "${SCRIPT_DIR}/.." && pwd)"
MODEL_FILE="${PROJECT_DIR}/models/best.pt"

SHOW_WIN="true"
DEVICE="auto"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --headless) SHOW_WIN="false"; shift ;;
    --device) DEVICE="$2"; shift 2 ;;
    *) echo "[ERROR] Unknown argument: $1"; exit 1 ;;
  esac
done

if [[ ! -f /opt/ros/humble/setup.bash ]]; then
  echo "[ERROR] ROS 2 Humble not found at /opt/ros/humble/setup.bash."
  exit 1
fi

if [[ ! -f "${PROJECT_DIR}/ros2_ws/install/setup.bash" ]]; then
  echo "[ERROR] ROS 2 workspace not built. Run ./scripts/setup.sh first."
  exit 1
fi

if [[ ! -f "${MODEL_FILE}" ]]; then
  echo "[ERROR] Trained model not found: ${MODEL_FILE}"
  exit 1
fi

set +u
source /opt/ros/humble/setup.bash
source "${PROJECT_DIR}/ros2_ws/install/setup.bash"
set -u

echo "[INFO] Launching ros_gz_bridge + bag_detection_node (device=${DEVICE}, show_window=${SHOW_WIN})..."
exec ros2 launch bag_perception perception.launch.py \
  model_path:="${MODEL_FILE}" \
  device:="${DEVICE}" \
  show_window:="${SHOW_WIN}"

