#!/usr/bin/env python3
"""
Run YOLOv8-Seg inference on a test image or directory of images and save
annotated outputs (colored instance masks, bounding boxes, class, confidence,
and total detected count) to results/predictions/.
"""

import argparse
import os
import sys
import time
from typing import List

import cv2
import numpy as np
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


def annotate_frame(frame: np.ndarray, result, alpha: float = 0.45) -> tuple[np.ndarray, int]:
    """Overlay instance masks, bounding boxes, labels, and instance count."""
    vis = frame.copy()
    h, w = vis.shape[:2]
    count = 0

    if result.boxes is not None and len(result.boxes) > 0:
        boxes = result.boxes.xyxy.cpu().numpy()
        confs = result.boxes.conf.cpu().numpy()
        clss = result.boxes.cls.cpu().numpy().astype(int)
        masks = result.masks.data.cpu().numpy() if result.masks is not None else None
        count = len(boxes)

        for i in range(count):
            color = PALETTE[i % len(PALETTE)]
            if masks is not None and i < len(masks):
                mask_u8 = (cv2.resize(masks[i], (w, h), interpolation=cv2.INTER_NEAREST) > 0.5).astype(np.uint8)
                mask = mask_u8.astype(bool)
                if mask.any():
                    colored = np.zeros_like(vis)
                    colored[mask] = color
                    vis[mask] = cv2.addWeighted(vis[mask], 1.0 - alpha, colored[mask], alpha, 0)
                    contours, _ = cv2.findContours(mask_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                    cv2.drawContours(vis, contours, -1, color, 2)

            x1, y1, x2, y2 = boxes[i].astype(int)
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

    cv2.rectangle(vis, (8, 8), (275, 42), (0, 0, 0), -1)
    cv2.putText(
        vis, f'Detected instances: {count}', (16, 32),
        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2,
    )
    return vis, count


def collect_images(source: str) -> List[str]:
    if os.path.isfile(source):
        return [source]
    exts = {'.jpg', '.jpeg', '.png', '.bmp'}
    return sorted(
        os.path.join(source, fn)
        for fn in os.listdir(source)
        if os.path.splitext(fn)[1].lower() in exts
    )


def main() -> int:
    parser = argparse.ArgumentParser(description='Test YOLOv8-Seg inference on image(s)')
    parser.add_argument('--model', default='models/best.pt', help='Model checkpoint path')
    parser.add_argument('--source', required=True, help='Image file or directory')
    parser.add_argument('--out-dir', default='results/predictions', help='Output directory')
    parser.add_argument('--conf', type=float, default=0.25, help='Confidence threshold')
    parser.add_argument('--imgsz', type=int, default=640, help='Inference image size')
    parser.add_argument('--device', default='cpu', help='Device (cpu or 0)')
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    images = collect_images(args.source)
    if not images:
        print(f'[ERROR] No images found at {args.source}', file=sys.stderr)
        return 1

    model = YOLO(args.model)
    for img_path in images:
        frame = cv2.imread(img_path)
        if frame is None:
            print(f'[WARN] Could not read {img_path}')
            continue
        t0 = time.perf_counter()
        results = model.predict(
            source=frame, conf=args.conf, imgsz=args.imgsz,
            device=args.device, verbose=False,
        )
        dt_ms = (time.perf_counter() - t0) * 1000.0
        vis, count = annotate_frame(frame, results[0])
        out_path = os.path.join(args.out_dir, os.path.basename(img_path))
        cv2.imwrite(out_path, vis)
        print(f'{os.path.basename(img_path)}: instances={count}, time={dt_ms:.1f}ms -> {out_path}')

    return 0


if __name__ == '__main__':
    sys.exit(main())

