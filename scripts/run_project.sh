#!/usr/bin/env bash
# One-command launcher for the Container Bag Detection & Instance Segmentation system.
# Usage: ./scripts/run_project.sh [--headless]

set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd -- "${SCRIPT_DIR}/.." && pwd)"
WORLD_FILE="${PROJECT_DIR}/gazebo/worlds/container_world.sdf"
MODEL_FILE="${PROJECT_DIR}/models/best.pt"

HEADLESS=false
if [[ "${1:-}" == "--headless" ]]; then
  HEADLESS=true
fi

echo "=== Container Bag Detection & Instance Segmentation ==="

# 1. Source ROS 2 Humble and workspace
set +u
source /opt/ros/humble/setup.bash
if [[ -f "${PROJECT_DIR}/ros2_ws/install/setup.bash" ]]; then
  source "${PROJECT_DIR}/ros2_ws/install/setup.bash"
else
  echo "[ERROR] ROS 2 workspace not built. Run: cd ${PROJECT_DIR}/ros2_ws && colcon build --symlink-install"
  exit 1
fi
set -u

# 2. Check trained model (no silent fallback)
if [[ ! -f "${MODEL_FILE}" ]]; then
  echo "[ERROR] Custom model not found at ${MODEL_FILE}."
  echo "        Train it first with: python3 ${PROJECT_DIR}/scripts/train_segmentation.py"
  exit 1
else
  echo "[OK] Found trained model: ${MODEL_FILE}"
fi

# 3. Check required CLI dependencies
for cmd in ign ros2 python3 setsid; do
  if ! command -v "${cmd}" >/dev/null 2>&1; then
    echo "[ERROR] Required command '${cmd}' not found in PATH."
    exit 1
  fi
done

# 3. Prevent duplicate Gazebo / bridge processes
if pgrep -f "parameter_bridge.*/camera/image_raw" >/dev/null 2>&1; then
  echo "[ERROR] A ros_gz_bridge for /camera/image_raw is already running. Stop it first to avoid duplicate publishers."
  exit 1
fi

GZ_PID=""
LAUNCH_PID=""

cleanup() {
  trap - EXIT INT TERM
  echo ""
  echo "[INFO] Shutting down perception node, bridge, and Gazebo..."
  if [[ -n "${LAUNCH_PID}" ]]; then
    kill -TERM -- "-${LAUNCH_PID}" 2>/dev/null || true
    wait "${LAUNCH_PID}" 2>/dev/null || true
  fi
  if [[ -n "${GZ_PID}" ]]; then
    kill -TERM -- "-${GZ_PID}" 2>/dev/null || true
    wait "${GZ_PID}" 2>/dev/null || true
  fi
  echo "[INFO] Shutdown complete."
}
trap cleanup EXIT INT TERM

# 4. Start Gazebo Fortress
if [[ "${HEADLESS}" == "true" ]]; then
  echo "[INFO] Starting Gazebo Fortress (headless)..."
  setsid ign gazebo -s -r "${WORLD_FILE}" &
  SHOW_WIN="false"
else
  echo "[INFO] Starting Gazebo Fortress GUI..."
  setsid ign gazebo -r "${WORLD_FILE}" &
  SHOW_WIN="true"
fi
GZ_PID=$!
sleep 4

# 5. Start ROS 2 bridge + bag_detection_node via perception.launch.py
echo "[INFO] Launching ros_gz_bridge and bag_detection_node..."
setsid ros2 launch bag_perception perception.launch.py \
  model_path:="${MODEL_FILE}" \
  device:=auto \
  show_window:="${SHOW_WIN}" &
LAUNCH_PID=$!

echo "[OK] System running. Topics: /camera/image_raw, /camera/segmented, /bag_detection/count"
echo "     Press Ctrl+C to stop."
wait "${LAUNCH_PID}"

