#!/usr/bin/env bash
# Setup script for Container Bag Detection & Instance Segmentation
# Target environment: Ubuntu 22.04, ROS 2 Humble, Gazebo Fortress, Python 3.10

set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd -- "${SCRIPT_DIR}/.." && pwd)"

echo "=== Setup: Container Bag Detection & Instance Segmentation ==="

# 1. Check required system tools
MISSING=()
for cmd in python3 ign ros2 colcon; do
  if ! command -v "${cmd}" >/dev/null 2>&1; then
    MISSING+=("${cmd}")
  fi
done

if [[ ! -f /opt/ros/humble/setup.bash ]]; then
  echo "[ERROR] ROS 2 Humble not found at /opt/ros/humble/setup.bash."
  echo "        Install ROS 2 Humble on Ubuntu 22.04 before running setup.sh."
  exit 1
fi

if [[ ${#MISSING[@]} -gt 0 ]]; then
  echo "[ERROR] Missing required system command(s): ${MISSING[*]}"
  echo "        Ensure ROS 2 Humble, Gazebo Fortress, and colcon are installed."
  exit 1
fi

# 2. Install Python dependencies
echo "[INFO] Installing Python dependencies from requirements.txt..."
python3 -m pip install -r "${PROJECT_DIR}/requirements.txt"

# 3. Build ROS 2 workspace
echo "[INFO] Building ROS 2 workspace (bag_perception)..."
set +u
source /opt/ros/humble/setup.bash
set -u
cd "${PROJECT_DIR}/ros2_ws"
colcon build --symlink-install

# 4. Verify custom model & dataset
if [[ -f "${PROJECT_DIR}/models/best.pt" ]]; then
  echo "[OK] Found trained model: ${PROJECT_DIR}/models/best.pt"
else
  echo "[WARN] Trained model not found at ${PROJECT_DIR}/models/best.pt."
fi

echo "[INFO] Validating dataset annotations..."
python3 "${PROJECT_DIR}/scripts/annotate_dataset.py" --dataset "${PROJECT_DIR}/dataset" --strict

echo ""
echo "[OK] Setup complete!"
echo "     Launch everything with: ./scripts/run_all.sh"
echo "     Or headless mode with:  ./scripts/run_all.sh --headless"

