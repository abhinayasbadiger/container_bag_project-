#!/usr/bin/env python3
"""
ROS 2 Live YOLOv8-Seg Bag Detection & Instance Segmentation Node.

Subscribes to /camera/image_raw, runs YOLOv8-Seg inference, renders individual
colored instance masks, bounding boxes, class labels, confidence scores, and
total detected count, publishes the annotated image on /camera/segmented, and
optionally displays an OpenCV window.
"""

import json
import os
import time
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np
import rclpy
import torch
from cv_bridge import CvBridge
from rclpy.node import Node
from sensor_msgs.msg import Image
from std_msgs.msg import Int32, String
from ultralytics import YOLO


PALETTE = [
    (46, 204, 113),
    (52, 152, 219),
    (231, 76, 60),
    (241, 196, 15),
    (155, 89, 182),
    (26, 188, 156),
    (230, 126, 34),
    (236, 240, 241),
]


class BagDetectionNode(Node):
    """ROS 2 node for real-time YOLOv8-Seg container bag segmentation."""

    def __init__(self) -> None:
        super().__init__('bag_detection_node')

        self.declare_parameter('camera_topic', '/camera/image_raw')
        self.declare_parameter('output_topic', '/camera/segmented')
        self.declare_parameter('count_topic', '/bag_detection/count')
        self.declare_parameter('model_path', 'models/best.pt')
        self.declare_parameter('conf_threshold', 0.40)
        self.declare_parameter('iou_threshold', 0.45)
        self.declare_parameter('imgsz', 512)
        self.declare_parameter('device', 'auto')
        self.declare_parameter('show_window', False)

        self.camera_topic = self.get_parameter('camera_topic').get_parameter_value().string_value
        self.output_topic = self.get_parameter('output_topic').get_parameter_value().string_value
        self.count_topic = self.get_parameter('count_topic').get_parameter_value().string_value
        self.model_path = self.get_parameter('model_path').get_parameter_value().string_value
        self.conf_threshold = self.get_parameter('conf_threshold').get_parameter_value().double_value
        self.iou_threshold = self.get_parameter('iou_threshold').get_parameter_value().double_value
        self.imgsz = self.get_parameter('imgsz').get_parameter_value().integer_value
        self.device = self.get_parameter('device').get_parameter_value().string_value
        self.show_window = self.get_parameter('show_window').get_parameter_value().bool_value

        if self.device not in {'auto', 'cpu', 'xpu'}:
            raise ValueError(f'Unsupported device "{self.device}". Choose auto, cpu, or xpu.')

        model_path = Path(self.model_path)
        if not model_path.is_file():
            err_msg = (
                f'Custom trained model checkpoint not found at "{self.model_path}". '
                f'Refusing to fall back to generic pretrained weights. '
                f'Train the model first with scripts/train_segmentation.py or pass a valid model_path.'
            )
            self.get_logger().error(err_msg)
            raise FileNotFoundError(err_msg)

        openvino_core = None
        if self.device in {'auto', 'xpu'}:
            try:
                from openvino import Core
            except ImportError as exc:
                if self.device == 'xpu':
                    raise RuntimeError('OpenVINO is required for device:=xpu. Install requirements.txt.') from exc
                self.get_logger().warning('OpenVINO is unavailable; using CPU inference.')
                self.device = 'cpu'
            else:
                try:
                    openvino_core = Core()
                    available_devices = openvino_core.available_devices
                except RuntimeError as exc:
                    if self.device == 'xpu':
                        raise RuntimeError(f'Could not initialize OpenVINO for GPU inference: {exc}') from exc
                    self.get_logger().warning(f'Could not initialize OpenVINO; using CPU inference: {exc}')
                    self.device = 'cpu'
                else:
                    if 'GPU' in available_devices:
                        self.device = 'xpu'
                    elif self.device == 'xpu':
                        raise RuntimeError(
                            f'Intel GPU inference was requested, but OpenVINO devices are {available_devices}.'
                        )
                    else:
                        self.device = 'cpu'
                        self.get_logger().info('OpenVINO GPU not found; using CPU inference.')

        if self.device in {'cpu', 'xpu'}:
            torch.set_num_threads(1 if self.device == 'xpu' else min(4, os.cpu_count() or 1))
            torch.set_num_interop_threads(1)
            cv2.setNumThreads(1)

        self.bridge = CvBridge()

        if self.device == 'xpu':
            openvino_dir = model_path.with_name(f'{model_path.stem}_openvino_model')
            xml_files = list(openvino_dir.glob('*.xml')) if openvino_dir.is_dir() else []
            bin_files = list(openvino_dir.glob('*.bin')) if openvino_dir.is_dir() else []
            checkpoint_mtime = model_path.stat().st_mtime
            export_matches_size = False
            if xml_files:
                cached_model = openvino_core.read_model(xml_files[0])
                input_shape = cached_model.input().get_partial_shape()
                export_matches_size = (
                    input_shape.is_static and list(input_shape.to_shape()[-2:]) == [self.imgsz, self.imgsz]
                )
            export_is_current = (
                xml_files
                and bin_files
                and export_matches_size
                and all(path.stat().st_mtime >= checkpoint_mtime for path in xml_files + bin_files)
            )
            if not export_is_current:
                self.get_logger().info(f'Exporting {self.model_path} to OpenVINO for Intel GPU inference.')
                openvino_dir = Path(YOLO(self.model_path).export(format='openvino', imgsz=self.imgsz))
            self.get_logger().info(f'Loading OpenVINO model for Intel GPU inference: {openvino_dir}')
            self.model = YOLO(str(openvino_dir))
        else:
            self.get_logger().info(f'Loading custom trained model: {self.model_path}')
            self.model = YOLO(self.model_path)
        self.pub_image = self.create_publisher(Image, self.output_topic, 10)
        self.pub_dashboard = self.create_publisher(Image, '/camera/dashboard', 10)
        self.pub_count = self.create_publisher(Int32, self.count_topic, 10)
        self.pub_detections = self.create_publisher(String, '/bag_detection/detections', 10)
        self.sub = self.create_subscription(Image, self.camera_topic, self.image_callback, 10)

        self._last_frame_time = 0.0
        self._frame_times: List[float] = []
        self._watchdog = self.create_timer(3.0, self._check_camera_health)

        self.get_logger().info(
            f'BagDetectionNode ready | sub={self.camera_topic} | pub={self.output_topic} | '
            f'conf={self.conf_threshold} | iou={self.iou_threshold} | imgsz={self.imgsz} | '
            f'device={self.device} | show_window={self.show_window}'
        )

    def _check_camera_health(self) -> None:
        if self._last_frame_time == 0.0:
            self.get_logger().warning(f'Waiting for first image on {self.camera_topic}...')
        elif (time.monotonic() - self._last_frame_time) > 3.0:
            self.get_logger().warning(
                f'Camera stream interrupted: no frames on {self.camera_topic} for '
                f'{time.monotonic() - self._last_frame_time:.1f}s'
            )

    def _render_predictions(
        self, frame: np.ndarray, result, infer_ms: float
    ) -> Tuple[np.ndarray, int, List[Dict[str, object]]]:
        """Draw colored instance masks, outlines, boxes, labels, and build metadata."""
        vis = frame.copy()
        h, w = vis.shape[:2]
        count = 0
        alpha = 0.42
        mask_overlay = np.zeros_like(vis)
        overlay_mask = np.zeros((h, w), dtype=bool)
        detections: List[Dict[str, object]] = []
        mask_contours = []

        if result.boxes is not None and len(result.boxes) > 0:
            boxes = result.boxes.xyxy.cpu().numpy()
            confs = result.boxes.conf.cpu().numpy()
            clss = result.boxes.cls.cpu().numpy().astype(int)
            masks = result.masks.data.cpu().numpy() if result.masks is not None else None
            count = len(boxes)

            for i in range(count):
                color = PALETTE[i % len(PALETTE)]
                mask_area_ratio = 0.0
                if masks is not None and i < len(masks):
                    mask_u8 = (cv2.resize(masks[i], (w, h), interpolation=cv2.INTER_NEAREST) > 0.5).astype(np.uint8)
                    mask = mask_u8.astype(bool)
                    if mask.any():
                        mask_area_ratio = float(mask.sum()) / float(h * w)
                        mask_overlay[mask] = color
                        overlay_mask |= mask
                        contours, _ = cv2.findContours(mask_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                        mask_contours.append((contours, color))

                x1, y1, x2, y2 = [int(v) for v in boxes[i]]
                cls_name = result.names.get(int(clss[i]), 'bag')
                detections.append({
                    'id': i + 1,
                    'class': cls_name,
                    'confidence': round(float(confs[i]), 4),
                    'bbox_xyxy': [x1, y1, x2, y2],
                    'mask_area_ratio': round(mask_area_ratio, 4),
                })

        if overlay_mask.any():
            blended = cv2.addWeighted(vis, 1.0 - alpha, mask_overlay, alpha, 0)
            vis[overlay_mask] = blended[overlay_mask]

        if result.boxes is not None and len(result.boxes) > 0:
            for contours, color in mask_contours:
                cv2.drawContours(vis, contours, -1, color, 2)
            for i, box in enumerate(boxes):
                color = PALETTE[i % len(PALETTE)]
                x1, y1, x2, y2 = box.astype(int)
                label = f'#{i+1} {confs[i]:.2f}'
                cv2.rectangle(vis, (x1, y1), (x2, y2), color, 1)
                (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.36, 1)
                lx = max(0, min(w - tw - 4, x1))
                ly = max(th + 4, y1)
                cv2.rectangle(vis, (lx, ly - th - 4), (lx + tw + 4, ly), (15, 15, 15), -1)
                cv2.putText(
                    vis, label, (lx + 2, ly - 2),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.36, color, 1, cv2.LINE_AA,
                )

        banner = f'Bags: {count} | {infer_ms:.0f}ms'
        cv2.rectangle(vis, (8, 8), (240, 40), (15, 18, 22), -1)
        cv2.rectangle(vis, (8, 8), (240, 40), (46, 204, 113), 1)
        cv2.putText(
            vis, banner, (16, 30),
            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (46, 204, 113), 2, cv2.LINE_AA,
        )
        return vis, count, detections

    def build_dashboard(
        self, raw: np.ndarray, seg: np.ndarray, count: int, infer_ms: float, fps: float
    ) -> np.ndarray:
        """Compose a clean side-by-side dashboard with measured telemetry."""
        h, w = raw.shape[:2]
        header_h = 44
        sub_h = 26
        footer_h = 38
        canvas = np.full((header_h + sub_h + h + footer_h, w * 2, 3), (30, 24, 20), dtype=np.uint8)

        # Header
        cv2.rectangle(canvas, (0, 0), (w * 2, header_h), (42, 27, 13), -1)
        cv2.putText(
            canvas,
            'CONTAINER BAG DETECTION & INSTANCE SEGMENTATION  |  ROS 2 Humble  |  YOLOv8n-Seg',
            (18, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (248, 242, 235), 2, cv2.LINE_AA,
        )

        # Panel labels
        cv2.putText(
            canvas, 'ORIGINAL GAZEBO CAMERA  (/camera/image_raw)',
            (18, header_h + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (210, 195, 180), 1, cv2.LINE_AA,
        )
        cv2.putText(
            canvas, 'YOLOv8n-SEG OUTPUT  (/camera/segmented)',
            (w + 18, header_h + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (113, 204, 46), 1, cv2.LINE_AA,
        )

        # Video frames + center divider
        y0 = header_h + sub_h
        canvas[y0:y0 + h, :w] = raw
        canvas[y0:y0 + h, w:w * 2] = seg
        cv2.line(canvas, (w, header_h), (w, y0 + h), (86, 72, 60), 2)

        # Footer telemetry (measured values only)
        fy = y0 + h
        cv2.rectangle(canvas, (0, fy), (w * 2, fy + footer_h), (42, 27, 13), -1)
        backend = 'OpenVINO Intel GPU' if self.device == 'xpu' else 'PyTorch CPU'
        status_text = 'DETECTING' if count > 0 else 'NO BAGS'
        status_color = (113, 204, 46) if count > 0 else (0, 190, 255)
        telemetry = (
            f'Bags: {count}   |   Latency: {infer_ms:.1f} ms   |   FPS: {fps:.1f}   |   '
            f'Backend: {backend}   |   Camera: LIVE'
        )
        cv2.putText(
            canvas, telemetry, (18, fy + 24),
            cv2.FONT_HERSHEY_SIMPLEX, 0.50, (240, 230, 220), 1, cv2.LINE_AA,
        )
        cv2.putText(
            canvas, status_text, (w * 2 - 125, fy + 24),
            cv2.FONT_HERSHEY_SIMPLEX, 0.52, status_color, 2, cv2.LINE_AA,
        )
        return canvas

    def image_callback(self, msg: Image) -> None:
        now = time.monotonic()
        if self._frame_times and (now - self._frame_times[-1]) > 1.5:
            self._frame_times.clear()
        self._last_frame_time = now
        self._frame_times.append(now)
        if len(self._frame_times) > 15:
            self._frame_times.pop(0)
        fps = 0.0
        if len(self._frame_times) >= 2:
            dt = self._frame_times[-1] - self._frame_times[0]
            if dt > 0:
                fps = (len(self._frame_times) - 1) / dt

        try:
            frame = self.bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')
        except Exception as exc:
            self.get_logger().error(f'CvBridge conversion failed: {exc}')
            return

        try:
            t0 = time.perf_counter()
            results = self.model.predict(
                source=frame,
                conf=self.conf_threshold,
                iou=self.iou_threshold,
                imgsz=self.imgsz,
                device=self.device,
                verbose=False,
            )
            infer_ms = (time.perf_counter() - t0) * 1000.0
            annotated, count, detections = self._render_predictions(frame, results[0], infer_ms)
        except Exception as exc:
            self.get_logger().error(f'Inference error (node kept alive): {exc}')
            return

        out_msg = self.bridge.cv2_to_imgmsg(annotated, encoding='bgr8')
        out_msg.header = msg.header
        self.pub_image.publish(out_msg)

        dashboard = self.build_dashboard(frame, annotated, count, infer_ms, fps)
        dash_msg = self.bridge.cv2_to_imgmsg(dashboard, encoding='bgr8')
        dash_msg.header = msg.header
        self.pub_dashboard.publish(dash_msg)

        count_msg = Int32()
        count_msg.data = count
        self.pub_count.publish(count_msg)

        det_msg = String()
        det_msg.data = json.dumps({
            'bag_count': count,
            'inference_ms': round(infer_ms, 2),
            'fps': round(fps, 2),
            'device': self.device,
            'detections': detections,
        })
        self.pub_detections.publish(det_msg)

        if self.show_window:
            cv2.imshow('Container Bag Detection & Instance Segmentation', dashboard)
            cv2.waitKey(1)


def main(args=None) -> None:
    rclpy.init(args=args)
    node = BagDetectionNode()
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

