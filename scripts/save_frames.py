#!/usr/bin/env python3
"""
ROS 2 Frame Saver for Container Bag Dataset Collection.

Subscribes to /camera/image_raw, converts messages with CvBridge, deduplicates
nearly identical consecutive frames, and saves unique RGB images into
dataset/images/{train,val,test}. Supports both headless automatic capture and
interactive manual capture.
"""

import argparse
import os
import sys
import time
from datetime import datetime

import cv2
import numpy as np
import rclpy
from cv_bridge import CvBridge
from rclpy.node import Node
from sensor_msgs.msg import Image


class FrameSaver(Node):
    """ROS 2 node that captures and saves non-duplicate camera frames."""

    def __init__(
        self,
        topic: str,
        output_dir: str,
        split: str,
        prefix: str,
        auto: bool,
        interval: float,
        max_frames: int,
        min_diff: float,
        headless: bool,
    ):
        super().__init__('frame_saver')
        self.bridge = CvBridge()
        self.output_dir = output_dir
        self.split = split
        self.prefix = prefix
        self.auto = auto
        self.interval = interval
        self.max_frames = max_frames
        self.min_diff = min_diff
        self.headless = headless

        for sub in ('train', 'val', 'test'):
            os.makedirs(os.path.join(self.output_dir, sub), exist_ok=True)

        self.saved_count = 0
        self.skipped_identical = 0
        self.last_saved_time = 0.0
        self.last_saved_gray = None
        self.done = False

        self.sub = self.create_subscription(Image, topic, self.image_callback, 10)
        mode_str = 'AUTO' if self.auto else 'MANUAL (S=Train, V=Val, T=Test, Q=Quit)'
        self.get_logger().info(
            f'FrameSaver started | topic={topic} | mode={mode_str} | '
            f'split={split} | interval={interval}s | min_diff={min_diff}'
        )

    def _is_significantly_different(self, frame: np.ndarray) -> bool:
        """Return True if frame differs enough from the last saved frame."""
        if self.last_saved_gray is None or self.min_diff <= 0.0:
            return True
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        mean_abs_diff = float(np.mean(np.abs(gray.astype(np.float32) - self.last_saved_gray.astype(np.float32))))
        return mean_abs_diff >= self.min_diff

    def _save_frame(self, frame: np.ndarray, target_split: str) -> str:
        """Save a frame with a unique filename and update counters."""
        ts = datetime.now().strftime('%Y%m%d_%H%M%S_%f')[:-3]
        filename = f'{self.prefix}_{ts}_{self.saved_count:04d}.jpg'
        path = os.path.join(self.output_dir, target_split, filename)
        cv2.imwrite(path, frame)
        self.saved_count += 1
        self.last_saved_time = time.monotonic()
        self.last_saved_gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        self.get_logger().info(
            f'Saved [{self.saved_count}] -> {path}'
        )
        return path

    def image_callback(self, msg: Image) -> None:
        if self.done:
            return

        try:
            frame = self.bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')
        except Exception as exc:
            self.get_logger().error(f'CvBridge conversion failed: {exc}')
            return

        now = time.monotonic()

        if self.auto:
            if (now - self.last_saved_time) >= self.interval:
                if self._is_significantly_different(frame):
                    self._save_frame(frame, self.split)
                else:
                    self.skipped_identical += 1
                    self.last_saved_time = now
                    self.get_logger().debug(
                        f'Skipped nearly identical frame (total skipped={self.skipped_identical})'
                    )

                if self.max_frames > 0 and self.saved_count >= self.max_frames:
                    self.get_logger().info(
                        f'Reached max_frames={self.max_frames}. Stopping.'
                    )
                    self.done = True
                    raise SystemExit(0)

        if not self.headless:
            display = frame.copy()
            cv2.putText(
                display,
                f'Saved: {self.saved_count} | Split: {self.split}',
                (12, 28),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 0),
                2,
            )
            cv2.imshow('FrameSaver (S=Train | V=Val | T=Test | Q=Quit)', display)
            key = cv2.waitKey(1) & 0xFF
            if key == ord('s'):
                self._save_frame(frame, 'train')
            elif key == ord('v'):
                self._save_frame(frame, 'val')
            elif key == ord('t'):
                self._save_frame(frame, 'test')
            elif key == ord('q'):
                self.done = True
                raise SystemExit(0)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description='Capture RGB frames from ROS 2 /camera/image_raw')
    parser.add_argument('--topic', default='/camera/image_raw', help='ROS 2 image topic')
    parser.add_argument('--output-dir', default='dataset/images', help='Base dataset images directory')
    parser.add_argument('--split', default='train', choices=['train', 'val', 'test'], help='Target split for auto mode')
    parser.add_argument('--prefix', default='bag', help='Filename prefix')
    parser.add_argument('--auto', action='store_true', help='Enable automatic interval capture')
    parser.add_argument('--interval', type=float, default=1.0, help='Seconds between automatic captures')
    parser.add_argument('--max-frames', type=int, default=0, help='Stop after saving N frames (0=unlimited)')
    parser.add_argument('--min-diff', type=float, default=1.5, help='Minimum mean pixel diff to avoid duplicates')
    parser.add_argument('--headless', action='store_true', help='Disable OpenCV GUI window')
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.headless and not args.auto:
        print('Error: --headless requires --auto mode.', file=sys.stderr)
        return 1

    rclpy.init()
    node = FrameSaver(
        topic=args.topic,
        output_dir=args.output_dir,
        split=args.split,
        prefix=args.prefix,
        auto=args.auto,
        interval=args.interval,
        max_frames=args.max_frames,
        min_diff=args.min_diff,
        headless=args.headless,
    )
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, SystemExit):
        pass
    finally:
        print(
            f'Summary: saved={node.saved_count}, skipped_identical={node.skipped_identical}'
        )
        node.destroy_node()
        if not args.headless:
            cv2.destroyAllWindows()
        if rclpy.ok():
            rclpy.shutdown()
    return 0


if __name__ == '__main__':
    sys.exit(main())
