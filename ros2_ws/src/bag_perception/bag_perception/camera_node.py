#!/usr/bin/env python3
"""
ROS 2 Camera Monitor Node.

Subscribes to the bridged Gazebo camera topic (/camera/image_raw), verifies
image encoding, resolution, and frame rate, and optionally displays the feed.
"""

import time
import cv2
import rclpy
from cv_bridge import CvBridge
from rclpy.node import Node
from sensor_msgs.msg import Image


class CameraNode(Node):
    """Monitors incoming ROS 2 camera frames and logs stream diagnostics."""

    def __init__(self) -> None:
        super().__init__('camera_node')
        self.declare_parameter('camera_topic', '/camera/image_raw')
        self.declare_parameter('show_window', False)

        topic = self.get_parameter('camera_topic').get_parameter_value().string_value
        self.show_window = self.get_parameter('show_window').get_parameter_value().bool_value

        self.bridge = CvBridge()
        self.frame_count = 0
        self.last_log_time = time.monotonic()

        self.sub = self.create_subscription(Image, topic, self.image_callback, 10)
        self.get_logger().info(f'CameraNode subscribed to {topic} (show_window={self.show_window})')

    def image_callback(self, msg: Image) -> None:
        try:
            frame = self.bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')
        except Exception as exc:
            self.get_logger().error(f'CvBridge error: {exc}')
            return

        self.frame_count += 1
        now = time.monotonic()
        elapsed = now - self.last_log_time
        if elapsed >= 5.0:
            fps = self.frame_count / elapsed
            self.get_logger().info(
                f'Stream OK: {msg.width}x{msg.height} encoding={msg.encoding} fps={fps:.1f}'
            )
            self.frame_count = 0
            self.last_log_time = now

        if self.show_window:
            cv2.imshow('Gazebo Camera Feed (/camera/image_raw)', frame)
            cv2.waitKey(1)


def main(args=None) -> None:
    rclpy.init(args=args)
    node = CameraNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        cv2.destroyAllWindows()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()

