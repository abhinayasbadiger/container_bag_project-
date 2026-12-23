# Container Bag Detection and Instance Segmentation Using ROS 2, Gazebo, and YOLOv8-Seg

[![Repository checks](https://github.com/abhinayasbadiger/container_bag_project-/actions/workflows/validate.yml/badge.svg)](https://github.com/abhinayasbadiger/container_bag_project-/actions/workflows/validate.yml)

[Project showcase website](https://abhinayasbadiger.github.io/container_bag_project-/)

An end-to-end robotics perception pipeline that detects and segments individual overlapping bags stacked inside an industrial shipping container using a static external RGB camera, **Gazebo Fortress 6.18.0**, **ROS 2 Humble**, and a custom-trained **Ultralytics YOLOv8n-Seg** model (`models/best.pt`) with optional **OpenVINO Intel GPU** acceleration.

---

## Live Preview & Demonstrations

![Container Bag Detection & Instance Segmentation Demo](results/screenshots/demo_preview.gif)

| Deliverable | Link | Details |
|---|---|---|
| **Full Demo Video** | [videos/demonstration.mp4](videos/demonstration.mp4) | `42.0s` — Live Gazebo + ROS 2 dashboard + 20 held-out test/val scenes |
| **Quick Demo Video** | [videos/quick_demo.mp4](videos/quick_demo.mp4) | `30.0s` — Recruiter-ready overview |
| **Technical Report** | [report/technical_report.pdf](report/technical_report.pdf) | Full methodology, dataset, training, evaluation, and screenshots |
| **Live Dashboard Screenshot** | [results/screenshots/live_dashboard.jpg](results/screenshots/live_dashboard.jpg) | `10` visible sacks detected, `28.4 ms`, `14.1 FPS` (OpenVINO Intel GPU) |

> **Note on browser-hosted live simulation:** GitHub Pages hosts static documentation only and cannot run Gazebo Fortress (`ogre2`). To avoid presenting a fake "live demo" button, this repository provides genuine recorded videos, animated previews, downloadable trained weights (`models/best.pt`), and one-command local reproducibility on Ubuntu 22.04.

---

## Key Features
- **Industrial Gazebo Fortress Simulation:** Corrugated steel shipping container, safety-yellow entrance portal, concrete dock apron with safety markings, overhead bay LED lighting, and 12 grounded rounded sacks stacked across 3 layers with overlap and partial occlusion.
- **Automated Ground-Truth Dataset Generation:** Uses Gazebo Fortress `SegmentationCamera` (`libignition-sensors6-segmentation_camera.so`) and `Label` plugins to generate paired RGB images and visibility-accurate YOLO polygon labels (`140` scenes, `1,586` instances).
- **Custom-Trained YOLOv8n-Seg (`models/best.pt`):** Single-class (`0: bag`) instance segmentation trained with `AdamW` (`lr0=0.001`, 20 epochs), with automatic OpenVINO Intel GPU acceleration when available and clean PyTorch CPU fallback.
- **ROS 2 Humble Live Perception Node:** Publishes colored per-instance masks, contours, bounding boxes, confidence scores, side-by-side telemetry dashboard (`/camera/dashboard`), integer counts (`/bag_detection/count`), and structured JSON detections (`/bag_detection/detections`).
- **One-Command Launch & CI Validation:** Includes `setup.sh`, `launch_simulation.sh`, `run_perception.sh`, `run_all.sh`, and GitHub Actions syntax/dataset checks.

---

## System Architecture

```mermaid
flowchart LR
    A["Gazebo Fortress 6.18.0\n(container_world.sdf)\n640x480 RGB @ 10 Hz"] --> B["ros_gz_bridge\n(parameter_bridge)"]
    B --> C["/camera/image_raw\n(sensor_msgs/msg/Image)"]
    C --> D["bag_detection_node.py\n(OpenVINO GPU / PyTorch CPU)\nmodels/best.pt"]
    D --> E["/camera/segmented\n(sensor_msgs/msg/Image)"]
    D --> F["/camera/dashboard\n(Side-by-side HUD)"]
    D --> G["/bag_detection/count\n(std_msgs/msg/Int32)"]
    D --> H["/bag_detection/detections\n(std_msgs/msg/String JSON)"]
```

---

## Dataset & Ground Truth
Generated with `scripts/generate_dataset_scenes.py` and strictly validated with `scripts/annotate_dataset.py --strict` (zero split overlap, zero invalid polygons):

| Split | RGB Images | Bag Instances | Missing / Invalid |
|---|---:|---:|---:|
| Train (70%) | 98 | 1,119 | 0 / 0 |
| Val (20%) | 28 | 310 | 0 / 0 |
| Test (10%) | 14 | 157 | 0 / 0 |
| **Total** | **140** | **1,586** | **0 / 0** |

> Raw PNG masks are processed **in memory** during capture and converted straight into normalized YOLO Segmentation 1.0 `.txt` polygons (`dataset/labels/{train,val,test}/`).

---

## Training & Evaluation Results (`models/best.pt`)
Trained on CPU (`AdamW`, `lr0=0.001`, `epochs=20`, `batch=8`, `imgsz=640`, `14m43s`):

| Split | Box P | Box R | Box mAP50 | Box mAP50-95 | Mask P | Mask R | Mask mAP50 | Mask mAP50-95 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Val (28 imgs, 310 inst) | 0.887 | 0.784 | 0.862 | 0.638 | 0.915 | 0.745 | 0.836 | 0.587 |
| **Test (14 imgs, 157 inst)** | **0.890** | **0.733** | **0.793** | **0.575** | **0.862** | **0.797** | **0.828** | **0.559** |

- **Offline PyTorch CPU (640px):** `51.0 ms/image` (`19.6 FPS`)
- **Live Upgraded World (OpenVINO Intel GPU, 512px, `conf=0.40`):** `28.4 ms` model latency, `14.1 FPS` live dashboard, **`10` visible sacks detected with zero pillar false positives** in the 12-bag container world.
- **Evaluation Artifacts:** `results/evaluation/metrics_test.json`, `results/evaluation/eval_test/`, `results/predictions/`.

---

## Live Dashboard Screenshot

![Live Side-by-Side Dashboard](results/screenshots/live_dashboard.jpg)

---

## Installation & Quick Start

**Target environment:** Ubuntu 22.04 LTS · ROS 2 Humble · Gazebo Fortress 6.18.0 · Python 3.10

```bash
# 1. Clone and run automated setup (installs Python deps, builds ROS 2 ws, validates dataset)
git clone https://github.com/abhinayasbadiger/container_bag_project-.git
cd container_bag_project-
./scripts/setup.sh

# 2. Launch everything (Gazebo GUI + ROS 2 bridge + YOLOv8n-Seg HUD dashboard)
./scripts/run_all.sh

# Or headless mode (no GUI windows):
./scripts/run_all.sh --headless
```

### Multi-Terminal Launch (Optional)
```bash
# Terminal 1 — Gazebo Simulation
./scripts/launch_simulation.sh

# Terminal 2 — Camera Bridge + Perception Node
./scripts/run_perception.sh

# Terminal 3 — Inspect ROS 2 Topics
source /opt/ros/humble/setup.bash
ros2 topic list
ros2 topic hz /camera/image_raw
ros2 topic hz /camera/segmented
ros2 topic echo /bag_detection/count
ros2 topic echo /bag_detection/detections --once
```

---

## ROS 2 Topics

| Topic | Type | Description |
|---|---|---|
| `/camera/image_raw` | `sensor_msgs/msg/Image` | Bridged `640×480` RGB stream from Gazebo static camera |
| `/camera/segmented` | `sensor_msgs/msg/Image` | Annotated frame with instance masks, contours, boxes, and IDs |
| `/camera/dashboard` | `sensor_msgs/msg/Image` | Side-by-side dashboard with measured latency, FPS, backend, and status |
| `/bag_detection/count` | `std_msgs/msg/Int32` | Total detected bag instances in the current frame |
| `/bag_detection/detections` | `std_msgs/msg/String` | JSON array of per-bag ID, class, confidence, bbox, and mask area ratio |

---

## Repository Structure
```
container_bag_project/
├── .github/workflows/validate.yml  # CI checks (Python syntax, shell syntax, strict dataset validation)
├── dataset/                        # 140 paired scenes (98 train / 28 val / 14 test) + bag_dataset.yaml
├── gazebo/
│   ├── worlds/container_world.sdf  # Industrial shipping container + 12 rounded sacks + static camera
│   ├── models/bag/                 # Reusable rounded sack model template
│   └── meshes/pillow_bag.obj       # Bag mesh asset
├── models/best.pt                  # Custom-trained YOLOv8n-Seg checkpoint (6.7 MB)
├── report/technical_report.pdf     # Updated PDF technical report
├── results/
│   ├── evaluation/                 # metrics_test.json + PR curves + confusion matrices
│   ├── predictions/                # Held-out test scene overlays
│   └── screenshots/                # live_dashboard.jpg, demo_preview.gif
├── ros2_ws/src/bag_perception/     # ROS 2 Humble package (bag_detection_node, camera_node, launch)
├── scripts/                        # setup, launch_simulation, run_perception, run_all, record_demo, etc.
└── videos/
    ├── demonstration.mp4           # 42.0s full demo video
    └── quick_demo.mp4              # 30.0s recruiter preview video
```

---

## Troubleshooting
- **Duplicate bridge error:** Stop the previous simulation (`Ctrl+C`) before relaunching `./scripts/run_all.sh`.
- **OpenVINO GPU unavailable:** Node logs a warning and falls back cleanly to PyTorch CPU; force CPU with `./scripts/run_perception.sh --device cpu`.
- **No messages received:** Ensure terminals share the same `ROS_DOMAIN_ID` and `IGN_PARTITION`.

## Limitations & Future Improvements
- **Simulation-only dataset (140 synthetic scenes):** Real-world deployment requires domain randomization with woven-sack textures and real-image fine-tuning.
- **RGB-only 2D segmentation:** Depth estimation, 3D pose estimation, and robotic grasp planning are not implemented in this version.
- **Severe occlusion:** Heavily occluded back-row bags (>80% hidden) reduce recall.
- **Future work:** Integrate a Gazebo `rgbd_camera` sensor for 3D centroid localization, add multi-view inspection, and export TensorRT engines for edge GPUs.

## References & Acknowledgements
- J. Yang et al., *"SCD: A Stacked Carton Dataset for Detection and Segmentation,"* Sensors, 2022.
- K. Wada et al., *"Instance Segmentation of Visible and Occluded Regions for Finding and Picking Target from a Pile of Objects,"* IEEE/RSJ IROS, 2018.
- G. Jocher et al., *Ultralytics YOLOv8*, 2023.
