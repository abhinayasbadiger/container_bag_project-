#!/usr/bin/env python3
"""
Record recruiter-ready demonstration videos and README animated GIF from the
actual running Gazebo Fortress + ROS 2 Humble + custom YOLOv8n-Seg pipeline:
  - videos/demonstration.mp4 (~42s full demo: live dashboard + 20 unseen scenes)
  - videos/quick_demo.mp4    (~30s short demo: live dashboard + 10 unseen scenes)
  - results/screenshots/demo_preview.gif (compact looping GIF for GitHub README)
"""

import os
import signal
import subprocess
import time
from pathlib import Path

import cv2
import numpy as np
import rclpy
from cv_bridge import CvBridge
from PIL import Image as PILImage
from sensor_msgs.msg import Image
from ultralytics import YOLO

from test_image import annotate_frame


def build_offline_dashboard(
    raw: np.ndarray, seg: np.ndarray, title_right: str, count: int, infer_ms: float
) -> np.ndarray:
    """Match the live ROS 2 node's side-by-side dashboard layout."""
    h, w = raw.shape[:2]
    header_h, sub_h, footer_h = 44, 26, 38
    canvas = np.full((header_h + sub_h + h + footer_h, w * 2, 3), (30, 24, 20), dtype=np.uint8)

    cv2.rectangle(canvas, (0, 0), (w * 2, header_h), (42, 27, 13), -1)
    cv2.putText(
        canvas,
        'CONTAINER BAG DETECTION & INSTANCE SEGMENTATION  |  ROS 2 Humble  |  YOLOv8n-Seg',
        (18, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (248, 242, 235), 2, cv2.LINE_AA,
    )
    cv2.putText(
        canvas, 'HELD-OUT TEST / VAL SCENE',
        (18, header_h + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (210, 195, 180), 1, cv2.LINE_AA,
    )
    cv2.putText(
        canvas, title_right,
        (w + 18, header_h + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (113, 204, 46), 1, cv2.LINE_AA,
    )

    y0 = header_h + sub_h
    canvas[y0:y0 + h, :w] = raw
    canvas[y0:y0 + h, w:w * 2] = seg
    cv2.line(canvas, (w, header_h), (w, y0 + h), (86, 72, 60), 2)

    fy = y0 + h
    cv2.rectangle(canvas, (0, fy), (w * 2, fy + footer_h), (42, 27, 13), -1)
    fps = (1000.0 / infer_ms) if infer_ms > 0 else 0.0
    cv2.putText(
        canvas,
        f'Bags: {count}   |   Model Latency: {infer_ms:.1f} ms   |   Est. FPS: {fps:.1f}   |   '
        f'Model: models/best.pt (PyTorch CPU)',
        (18, fy + 24), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (240, 230, 220), 1, cv2.LINE_AA,
    )
    cv2.putText(
        canvas, 'DETECTING' if count > 0 else 'NO BAGS',
        (w * 2 - 125, fy + 24), cv2.FONT_HERSHEY_SIMPLEX, 0.52,
        (113, 204, 46) if count > 0 else (0, 190, 255), 2, cv2.LINE_AA,
    )
    return canvas


def main() -> int:
    project_dir = Path(__file__).resolve().parent.parent
    model_path = project_dir / 'models' / 'best.pt'
    world_path = project_dir / 'gazebo' / 'worlds' / 'container_world.sdf'
    if not model_path.is_file():
        raise FileNotFoundError(f'Custom trained model not found at {model_path}')

    videos_dir = project_dir / 'videos'
    shots_dir = project_dir / 'results' / 'screenshots'
    videos_dir.mkdir(parents=True, exist_ok=True)
    shots_dir.mkdir(parents=True, exist_ok=True)

    full_path = videos_dir / 'demonstration.mp4'
    quick_path = videos_dir / 'quick_demo.mp4'
    gif_path = shots_dir / 'demo_preview.gif'

    fps = 10.0
    frame_w, frame_h = 1280, 588
    full_writer = cv2.VideoWriter(str(full_path), cv2.VideoWriter_fourcc(*'mp4v'), fps, (frame_w, frame_h))
    quick_writer = cv2.VideoWriter(str(quick_path), cv2.VideoWriter_fourcc(*'mp4v'), fps, (frame_w, frame_h))

    os.environ['IGN_PARTITION'] = 'bag_demo_v2'
    os.environ['ROS_DOMAIN_ID'] = '49'
    env = os.environ.copy()

    gz_proc = subprocess.Popen(
        ['ign', 'gazebo', '-s', '-r', str(world_path)],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        env=env, preexec_fn=os.setsid,
    )
    time.sleep(3.0)
    launch_proc = subprocess.Popen(
        [
            'ros2', 'launch', 'bag_perception', 'perception.launch.py',
            f'model_path:={model_path}',
            'device:=auto',
            'show_window:=false',
            'conf_threshold:=0.40',
            'iou_threshold:=0.45',
        ],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        env=env, preexec_fn=os.setsid,
    )

    gif_frames = []
    full_count = 0
    quick_count = 0

    try:
        rclpy.init()
        node = rclpy.create_node('demo_recorder')
        bridge = CvBridge()
        latest = {'dash': None}

        def dash_cb(msg: Image) -> None:
            latest['dash'] = bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')

        node.create_subscription(Image, '/camera/dashboard', dash_cb, 10)

        # Wait until live dashboard is warmed up (skip very first warmup frame)
        deadline = time.monotonic() + 20.0
        seen = 0
        while time.monotonic() < deadline and seen < 4:
            before = latest['dash']
            rclpy.spin_once(node, timeout_sec=0.1)
            if latest['dash'] is not None and latest['dash'] is not before:
                seen += 1

        if latest['dash'] is not None:
            # Save the cleanest live screenshot too
            cv2.imwrite(str(shots_dir / 'live_dashboard.jpg'), latest['dash'])
            cv2.imwrite(str(shots_dir / 'live_side_by_side.jpg'), latest['dash'])
            # 12 seconds (120 frames) of live Gazebo + ROS 2 dashboard
            for idx in range(120):
                rclpy.spin_once(node, timeout_sec=0.05)
                frame = cv2.resize(latest['dash'], (frame_w, frame_h))
                full_writer.write(frame)
                quick_writer.write(frame)
                full_count += 1
                quick_count += 1
                if idx in (10, 60, 110):
                    rgb_small = cv2.cvtColor(cv2.resize(frame, (800, 368)), cv2.COLOR_BGR2RGB)
                    gif_frames.append(PILImage.fromarray(rgb_small))

        node.destroy_node()
        rclpy.shutdown()
    finally:
        for proc in (launch_proc, gz_proc):
            try:
                os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
                proc.wait(timeout=3)
            except Exception:
                try:
                    os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
                except Exception:
                    pass

    # Part 2: Diverse held-out test & val scenes using models/best.pt
    model = YOLO(str(model_path))
    scene_files = []
    for d in (project_dir / 'dataset' / 'images' / 'test', project_dir / 'dataset' / 'images' / 'val'):
        if d.is_dir():
            for fn in sorted(os.listdir(d)):
                if fn.endswith('.jpg'):
                    scene_files.append(d / fn)

    for s_idx, spath in enumerate(scene_files[:20]):
        img = cv2.imread(str(spath))
        if img is None:
            continue
        t0 = time.perf_counter()
        res = model.predict(source=img, conf=0.40, iou=0.45, imgsz=640, device='cpu', verbose=False)[0]
        infer_ms = (time.perf_counter() - t0) * 1000.0
        seg_vis, count = annotate_frame(img, res)
        dash = build_offline_dashboard(
            img, seg_vis, f'CUSTOM YOLOv8n-SEG  ({spath.name})', count, infer_ms
        )
        dash = cv2.resize(dash, (frame_w, frame_h))
        # Hold each scene 1.5s in full demo (30s for 20 scenes -> 42s total)
        for _ in range(15):
            full_writer.write(dash)
            full_count += 1
        # Hold first 10 scenes 1.8s in quick demo (18s + 12s live = 30s total)
        if s_idx < 10:
            for _ in range(18):
                quick_writer.write(dash)
                quick_count += 1
        if s_idx in (0, 3, 6, 9, 12):
            rgb_small = cv2.cvtColor(cv2.resize(dash, (800, 368)), cv2.COLOR_BGR2RGB)
            gif_frames.append(PILImage.fromarray(rgb_small))

    full_writer.release()
    quick_writer.release()

    if gif_frames:
        gif_frames[0].save(
            str(gif_path),
            save_all=True,
            append_images=gif_frames[1:],
            duration=1100,
            loop=0,
            optimize=True,
        )

    print(f'Full demo:  {full_count} frames ({full_count / fps:.1f}s) -> {full_path}')
    print(f'Quick demo: {quick_count} frames ({quick_count / fps:.1f}s) -> {quick_path}')
    print(f'README GIF: {len(gif_frames)} frames -> {gif_path}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
