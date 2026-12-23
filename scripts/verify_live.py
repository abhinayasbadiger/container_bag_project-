#!/usr/bin/env python3
"""
End-to-end live verification of the upgraded Gazebo Fortress industrial container
world + ros_gz_bridge + bag_detection_node (HUD dashboard + JSON detections).
"""

import os
import signal
import subprocess
import time
from pathlib import Path

import cv2
import rclpy
from cv_bridge import CvBridge
from sensor_msgs.msg import Image
from std_msgs.msg import Int32, String


def calc_hz(ts: list[float]) -> float:
    if len(ts) < 2:
        return 0.0
    dt = ts[-1] - ts[0]
    return (len(ts) - 1) / dt if dt > 0 else 0.0


def main() -> int:
    project_dir = Path(__file__).resolve().parent.parent
    model_path = project_dir / 'models' / 'best.pt'
    world_path = project_dir / 'gazebo' / 'worlds' / 'container_world.sdf'
    if not model_path.is_file():
        raise FileNotFoundError(f'Missing trained model: {model_path}')

    os.environ['IGN_PARTITION'] = 'bag_live_verify_v2'
    os.environ['ROS_DOMAIN_ID'] = '48'
    env = os.environ.copy()

    gz_proc = subprocess.Popen(
        ['ign', 'gazebo', '-s', '-r', str(world_path)],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        env=env, preexec_fn=os.setsid,
    )
    time.sleep(3.5)

    launch_proc = subprocess.Popen(
        [
            'ros2', 'launch', 'bag_perception', 'perception.launch.py',
            f'model_path:={model_path}',
            'device:=auto',
            'show_window:=false',
            'conf_threshold:=0.40',
            'iou_threshold:=0.45',
        ],
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
        env=env, preexec_fn=os.setsid,
    )

    state = {
        'raw': None, 'seg': None, 'dash': None,
        'counts': [], 'det_json': None,
        'raw_ts': [], 'seg_ts': [], 'dash_ts': [],
    }
    try:
        rclpy.init()
        node = rclpy.create_node('live_verifier')
        bridge = CvBridge()

        def raw_cb(msg: Image) -> None:
            state['raw'] = bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')
            state['raw_ts'].append(time.monotonic())

        def seg_cb(msg: Image) -> None:
            state['seg'] = bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')
            state['seg_ts'].append(time.monotonic())

        def dash_cb(msg: Image) -> None:
            state['dash'] = bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')
            state['dash_ts'].append(time.monotonic())

        def cnt_cb(msg: Int32) -> None:
            state['counts'].append(msg.data)

        def det_cb(msg: String) -> None:
            state['det_json'] = msg.data

        node.create_subscription(Image, '/camera/image_raw', raw_cb, 10)
        node.create_subscription(Image, '/camera/segmented', seg_cb, 10)
        node.create_subscription(Image, '/camera/dashboard', dash_cb, 10)
        node.create_subscription(Int32, '/bag_detection/count', cnt_cb, 10)
        node.create_subscription(String, '/bag_detection/detections', det_cb, 10)

        t_start = time.monotonic()
        while time.monotonic() - t_start < 22.0 and (
            len(state['raw_ts']) < 12
            or len(state['seg_ts']) < 8
            or len(state['dash_ts']) < 8
            or not any(count > 0 for count in state['counts'])
            or state['det_json'] is None
        ):
            rclpy.spin_once(node, timeout_sec=0.1)

        topics = sorted(name for name, _ in node.get_topic_names_and_types())
        print('ROS 2 Topics:', topics)
        print(f"/camera/image_raw: count={len(state['raw_ts'])}, hz={calc_hz(state['raw_ts']):.2f}")
        print(f"/camera/segmented: count={len(state['seg_ts'])}, hz={calc_hz(state['seg_ts']):.2f}")
        print(f"/camera/dashboard: count={len(state['dash_ts'])}, hz={calc_hz(state['dash_ts']):.2f}")
        print(f"/bag_detection/count samples: {state['counts'][-10:]}")
        if state['det_json']:
            print(f"/bag_detection/detections sample: {state['det_json'][:400]}...")

        out_dir = project_dir / 'results' / 'screenshots'
        out_dir.mkdir(parents=True, exist_ok=True)
        if state['raw'] is not None:
            cv2.imwrite(str(out_dir / 'live_raw.jpg'), state['raw'])
        if state['seg'] is not None:
            cv2.imwrite(str(out_dir / 'live_segmented.jpg'), state['seg'])
        if state['dash'] is not None:
            cv2.imwrite(str(out_dir / 'live_dashboard.jpg'), state['dash'])
            cv2.imwrite(str(out_dir / 'live_side_by_side.jpg'), state['dash'])
            print('Saved live_raw.jpg, live_segmented.jpg, live_dashboard.jpg, live_side_by_side.jpg')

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
        if launch_proc.stdout is not None:
            out = launch_proc.stdout.read()
            if out:
                print('=== launch stdout ===')
                print(out[-1500:])

    return 0 if (
        state['raw'] is not None
        and state['seg'] is not None
        and state['dash'] is not None
        and any(count > 0 for count in state['counts'])
        and state['det_json'] is not None
    ) else 1


if __name__ == '__main__':
    raise SystemExit(main())
