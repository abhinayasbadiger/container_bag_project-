#!/usr/bin/env python3
"""
Generate diverse Gazebo Fortress container+bag scenes and capture paired
RGB images + simulator-rendered instance segmentation ground-truth labels
via Gazebo Fortress's SegmentationCameraSensor (/seg_cam/labels_map) and
Label plugin (label=1 for bags, 0 for background).

Outputs:
  dataset/images/{train,val,test}/scene_XXX.jpg
  dataset/labels/{train,val,test}/scene_XXX.txt  (YOLO Segmentation 1.0)
"""

import argparse
import os
import random
import signal
import subprocess
import tempfile
import time
from typing import List, Tuple

import cv2
import numpy as np
import rclpy
from cv_bridge import CvBridge
from sensor_msgs.msg import Image


BAG_COLORS = [
    ("0.90 0.90 0.87 1", "0.92 0.92 0.90 1"),  # white/cream
    ("0.85 0.68 0.12 1", "0.90 0.72 0.15 1"),  # yellow
    ("0.76 0.72 0.64 1", "0.80 0.76 0.68 1"),  # burlap tan
    ("0.80 0.82 0.85 1", "0.84 0.86 0.89 1"),  # light grey
    ("0.65 0.72 0.78 1", "0.70 0.77 0.83 1"),  # muted blue-grey
]


def _bag_sdf(idx: int, pose: Tuple[float, float, float, float, float, float],
             size: Tuple[float, float, float], color: Tuple[str, str],
             rounded: bool) -> str:
    x, y, z, r, p, yaw = pose
    sx, sy, sz = size
    amb, diff = color
    label_plugin = (
        '<plugin filename="libignition-gazebo-label-system.so" '
        'name="ignition::gazebo::systems::Label"><label>1</label></plugin>'
    )
    if not rounded:
        return f"""
    <model name="bag_{idx}">
      <static>true</static>
      <pose>{x:.3f} {y:.3f} {z:.3f} {r:.3f} {p:.3f} {yaw:.3f}</pose>
      <link name="link">
        <visual name="vis">
          <geometry><box><size>{sx:.3f} {sy:.3f} {sz:.3f}</size></box></geometry>
          <material><ambient>{amb}</ambient><diffuse>{diff}</diffuse></material>
        </visual>
      </link>
      {label_plugin}
    </model>"""

    rad = sz * 0.45
    core_x = max(0.15, sx - 2 * rad * 0.5)
    core_y = max(0.25, sy - 2 * rad * 0.5)
    return f"""
    <model name="bag_{idx}">
      <static>true</static>
      <pose>{x:.3f} {y:.3f} {z:.3f} {r:.3f} {p:.3f} {yaw:.3f}</pose>
      <link name="link">
        <visual name="core">
          <geometry><box><size>{core_x:.3f} {core_y:.3f} {sz:.3f}</size></box></geometry>
          <material><ambient>{amb}</ambient><diffuse>{diff}</diffuse></material>
        </visual>
        <visual name="left_edge">
          <pose>{-core_x/2:.3f} 0 0 1.5708 0 0</pose>
          <geometry><cylinder><radius>{rad:.3f}</radius><length>{core_y:.3f}</length></cylinder></geometry>
          <material><ambient>{amb}</ambient><diffuse>{diff}</diffuse></material>
        </visual>
        <visual name="right_edge">
          <pose>{core_x/2:.3f} 0 0 1.5708 0 0</pose>
          <geometry><cylinder><radius>{rad:.3f}</radius><length>{core_y:.3f}</length></cylinder></geometry>
          <material><ambient>{amb}</ambient><diffuse>{diff}</diffuse></material>
        </visual>
      </link>
      {label_plugin}
    </model>"""


def build_world_sdf(seed: int) -> str:
    rng = random.Random(seed)
    sun_dir_x = rng.uniform(0.3, 0.85)
    sun_dir_y = rng.uniform(-0.35, 0.35)
    sun_dir_z = rng.uniform(-0.9, -0.5)
    sun_int = rng.uniform(0.65, 1.0)
    cam_x = rng.uniform(-2.40, -1.95)
    cam_y = rng.uniform(-0.20, 0.20)
    cam_z = rng.uniform(1.25, 1.55)
    cam_pitch = rng.uniform(0.14, 0.24)
    cam_yaw = rng.uniform(-0.06, 0.06)

    num_bags = rng.randint(8, 16)
    bags_xml: List[str] = []
    base_z = 0.22
    layer_h = 0.23
    placed_xy: List[Tuple[float, float, int]] = []

    for i in range(num_bags):
        layer = 0 if i < 5 else (1 if i < 11 else 2)
        if layer == 0:
            x = rng.uniform(0.42, 1.55)
            y = rng.uniform(-0.70, 0.70)
        elif layer == 1 and placed_xy:
            px, py, _ = rng.choice([p for p in placed_xy if p[2] == 0])
            x = max(0.38, min(1.85, px + rng.uniform(-0.18, 0.22)))
            y = max(-0.70, min(0.70, py + rng.uniform(-0.18, 0.18)))
        else:
            cands = [p for p in placed_xy if p[2] == 1] or placed_xy
            px, py, _ = rng.choice(cands)
            x = max(0.42, min(1.90, px + rng.uniform(-0.14, 0.18)))
            y = max(-0.65, min(0.65, py + rng.uniform(-0.14, 0.14)))

        z = base_z + layer * layer_h + rng.uniform(-0.01, 0.02)
        roll = rng.uniform(-0.06, 0.06)
        pitch = rng.uniform(-0.06, 0.06)
        # Mix horizontal and rotated/vertical-ish orientations
        yaw = rng.choice([0.0, 1.5708]) + rng.uniform(-0.45, 0.45)
        sx = rng.uniform(0.44, 0.54)
        sy = rng.uniform(0.64, 0.78)
        sz = rng.uniform(0.21, 0.26)
        color = rng.choice(BAG_COLORS)
        rounded = rng.random() < 0.65

        placed_xy.append((x, y, layer))
        bags_xml.append(_bag_sdf(i + 1, (x, y, z, roll, pitch, yaw), (sx, sy, sz), color, rounded))

    return f"""<?xml version="1.0" ?>
<sdf version="1.8">
  <world name="container_world">
    <physics name="1ms" type="ignored">
      <max_step_size>0.001</max_step_size>
      <real_time_factor>1.0</real_time_factor>
    </physics>
    <plugin filename="libignition-gazebo-physics-system.so" name="ignition::gazebo::systems::Physics"/>
    <plugin filename="libignition-gazebo-sensors-system.so" name="ignition::gazebo::systems::Sensors">
      <render_engine>ogre2</render_engine>
    </plugin>
    <plugin filename="libignition-gazebo-scene-broadcaster-system.so" name="ignition::gazebo::systems::SceneBroadcaster"/>

    <light type="directional" name="sun">
      <cast_shadows>true</cast_shadows>
      <pose>-3 0 5 0 0.7 0</pose>
      <diffuse>{sun_int:.2f} {sun_int:.2f} {sun_int:.2f} 1</diffuse>
      <specular>0.3 0.3 0.3 1</specular>
      <direction>{sun_dir_x:.2f} {sun_dir_y:.2f} {sun_dir_z:.2f}</direction>
    </light>

    <model name="ground_plane">
      <static>true</static>
      <link name="link">
        <visual name="vis">
          <geometry><plane><normal>0 0 1</normal><size>20 20</size></plane></geometry>
          <material><ambient>0.4 0.4 0.4 1</ambient><diffuse>0.4 0.4 0.4 1</diffuse></material>
        </visual>
      </link>
    </model>

    <model name="container">
      <static>true</static>
      <pose>1.5 0 0 0 0 0</pose>
      <link name="floor">
        <pose>0 0 0.05 0 0 0</pose>
        <visual name="vis">
          <geometry><box><size>3.0 2.4 0.1</size></box></geometry>
          <material><ambient>0.3 0.25 0.2 1</ambient><diffuse>0.3 0.25 0.2 1</diffuse></material>
        </visual>
      </link>
      <link name="back_wall">
        <pose>1.45 0 1.25 0 0 0</pose>
        <visual name="vis">
          <geometry><box><size>0.1 2.4 2.4</size></box></geometry>
          <material><ambient>0.25 0.3 0.35 1</ambient><diffuse>0.25 0.3 0.35 1</diffuse></material>
        </visual>
      </link>
      <link name="left_wall">
        <pose>0 1.15 1.25 0 0 0</pose>
        <visual name="vis">
          <geometry><box><size>3.0 0.1 2.4</size></box></geometry>
          <material><ambient>0.25 0.3 0.35 1</ambient><diffuse>0.25 0.3 0.35 1</diffuse></material>
        </visual>
      </link>
      <link name="right_wall">
        <pose>0 -1.15 1.25 0 0 0</pose>
        <visual name="vis">
          <geometry><box><size>3.0 0.1 2.4</size></box></geometry>
          <material><ambient>0.25 0.3 0.35 1</ambient><diffuse>0.25 0.3 0.35 1</diffuse></material>
        </visual>
      </link>
    </model>
    {''.join(bags_xml)}
    <model name="static_camera">
      <static>true</static>
      <pose>{cam_x:.3f} {cam_y:.3f} {cam_z:.3f} 0 {cam_pitch:.3f} {cam_yaw:.3f}</pose>
      <link name="camera_link">
        <sensor name="rgb_camera" type="camera">
          <always_on>true</always_on>
          <update_rate>10</update_rate>
          <topic>/bag_gen/camera/image_raw</topic>
          <camera>
            <horizontal_fov>1.047</horizontal_fov>
            <image><width>640</width><height>480</height><format>R8G8B8</format></image>
            <clip><near>0.1</near><far>20.0</far></clip>
          </camera>
        </sensor>
        <sensor name="seg_camera" type="segmentation">
          <always_on>true</always_on>
          <update_rate>10</update_rate>
          <topic>/bag_gen/seg_cam</topic>
          <camera>
            <segmentation_type>instance</segmentation_type>
            <horizontal_fov>1.047</horizontal_fov>
            <image><width>640</width><height>480</height></image>
            <clip><near>0.1</near><far>20.0</far></clip>
          </camera>
        </sensor>
      </link>
    </model>
  </world>
</sdf>
"""


def labels_map_to_yolo_polygons(labels_map: np.ndarray, min_area: int = 80) -> List[str]:
    """
    Convert Gazebo Fortress instance labels_map (H, W, 3) uint8 rgb8 into
    YOLO Segmentation 1.0 polygon lines (class_id == 0).
    Channel 2 holds semantic label (1 == bag); channels 0+1*256 hold instance id.
    """
    h, w = labels_map.shape[:2]
    bag_mask = labels_map[:, :, 2] == 1
    if not np.any(bag_mask):
        return []

    inst_ids = labels_map[:, :, 0].astype(np.int32) + 256 * labels_map[:, :, 1].astype(np.int32)
    unique_ids = np.unique(inst_ids[bag_mask])

    lines: List[str] = []
    for uid in unique_ids:
        if uid == 0:
            continue
        mask = ((inst_ids == uid) & bag_mask).astype(np.uint8) * 255
        if cv2.countNonZero(mask) < min_area:
            continue

        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            continue
        # Take the largest visible contour for this instance (or all large pieces)
        for cnt in contours:
            if cv2.contourArea(cnt) < min_area:
                continue
            approx = cv2.approxPolyDP(cnt, epsilon=1.5, closed=True)
            if len(approx) < 3:
                continue
            pts = approx.reshape(-1, 2)
            coords = []
            for px, py in pts:
                nx = min(1.0, max(0.0, float(px) / float(w)))
                ny = min(1.0, max(0.0, float(py) / float(h)))
                coords.append(f'{nx:.6f} {ny:.6f}')
            lines.append('0 ' + ' '.join(coords))
    return lines


def capture_paired_frame(world_path: str, out_img: str, out_lbl: str) -> int:
    """Launch isolated Gazebo + bridge, capture RGB + labels_map, write YOLO labels."""
    env = os.environ.copy()
    env['IGN_PARTITION'] = 'bag_gen'
    env['ROS_DOMAIN_ID'] = '42'

    gz_proc = subprocess.Popen(
        ['ign', 'gazebo', '-s', '-r', world_path],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        env=env, preexec_fn=os.setsid,
    )
    br_proc = subprocess.Popen(
        ['ros2', 'run', 'ros_gz_bridge', 'parameter_bridge',
         '/bag_gen/camera/image_raw@sensor_msgs/msg/Image[ignition.msgs.Image',
         '/bag_gen/seg_cam/labels_map@sensor_msgs/msg/Image[ignition.msgs.Image'],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        env=env, preexec_fn=os.setsid,
    )

    bridge = CvBridge()
    node = rclpy.create_node('paired_capture_tmp')
    got = {'rgb': None, 'seg': None}

    def rgb_cb(msg: Image) -> None:
        if got['rgb'] is None:
            got['rgb'] = bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')

    def seg_cb(msg: Image) -> None:
        if got['seg'] is None:
            got['seg'] = bridge.imgmsg_to_cv2(msg, desired_encoding='passthrough')

    s1 = node.create_subscription(Image, '/bag_gen/camera/image_raw', rgb_cb, 10)
    s2 = node.create_subscription(Image, '/bag_gen/seg_cam/labels_map', seg_cb, 10)

    n_instances = 0
    try:
        deadline = time.monotonic() + 14.0
        while time.monotonic() < deadline and (got['rgb'] is None or got['seg'] is None):
            rclpy.spin_once(node, timeout_sec=0.1)

        if got['rgb'] is not None and got['seg'] is not None:
            lines = labels_map_to_yolo_polygons(got['seg'])
            if lines:
                cv2.imwrite(out_img, got['rgb'])
                with open(out_lbl, 'w', encoding='utf-8') as f:
                    f.write('\n'.join(lines) + '\n')
                n_instances = len(lines)
    finally:
        node.destroy_subscription(s1)
        node.destroy_subscription(s2)
        node.destroy_node()
        for proc in (br_proc, gz_proc):
            try:
                os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
                proc.wait(timeout=3)
            except Exception:
                try:
                    os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
                except Exception:
                    pass
    return n_instances


def main() -> None:
    parser = argparse.ArgumentParser(description='Generate paired RGB + Gazebo SegmentationCamera dataset')
    parser.add_argument('--num-scenes', type=int, default=120, help='Total scenes to generate')
    parser.add_argument('--dataset-dir', default='dataset', help='Dataset root')
    args = parser.parse_args()

    for kind in ('images', 'labels'):
        for s in ('train', 'val', 'test'):
            os.makedirs(os.path.join(args.dataset_dir, kind, s), exist_ok=True)

    rclpy.init()
    n_train = int(round(args.num_scenes * 0.7))
    n_val = int(round(args.num_scenes * 0.2))

    captured = 0
    total_inst = 0
    with tempfile.TemporaryDirectory() as tmpdir:
        for i in range(args.num_scenes):
            split = 'train' if i < n_train else ('val' if i < n_train + n_val else 'test')
            sdf_path = os.path.join(tmpdir, f'scene_{i:03d}.sdf')
            with open(sdf_path, 'w') as f:
                f.write(build_world_sdf(seed=2000 + i))

            out_img = os.path.join(args.dataset_dir, 'images', split, f'scene_{i:03d}.jpg')
            out_lbl = os.path.join(args.dataset_dir, 'labels', split, f'scene_{i:03d}.txt')
            n_inst = capture_paired_frame(sdf_path, out_img, out_lbl)
            if n_inst > 0:
                captured += 1
                total_inst += n_inst
                print(f'[{captured}/{args.num_scenes}] {split}/scene_{i:03d}: {n_inst} bag instances')
            else:
                print(f'[WARN] Failed/empty scene {i:03d}')
    rclpy.shutdown()
    print(f'Done. Captured {captured}/{args.num_scenes} paired scenes ({total_inst} total bag instances).')


if __name__ == '__main__':
    main()
