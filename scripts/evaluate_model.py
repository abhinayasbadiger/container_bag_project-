#!/usr/bin/env python3
"""
YOLOv8-Seg Evaluation Script.

Computes Precision, Recall, Box mAP50, Box mAP50-95, Mask mAP50, Mask mAP50-95,
inference latency (ms/image), and FPS using Ultralytics validation on the
configured dataset split, and saves metrics + visual outputs to results/evaluation/.
"""

import argparse
import json
import os
import sys

from ultralytics import YOLO

from annotate_dataset import inspect_dataset


def main() -> int:
    parser = argparse.ArgumentParser(description='Evaluate YOLOv8-Seg model')
    parser.add_argument('--model', default='models/best.pt', help='Path to trained model weights')
    parser.add_argument('--data', default='dataset/bag_dataset.yaml', help='Dataset YAML path')
    parser.add_argument('--dataset-dir', default='dataset', help='Dataset root for label pre-check')
    parser.add_argument('--split', default='val', choices=['val', 'test'], help='Dataset split to evaluate')
    parser.add_argument('--imgsz', type=int, default=640, help='Image size')
    parser.add_argument('--conf', type=float, default=0.25, help='Confidence threshold')
    parser.add_argument('--device', default='cpu', help='Device (cpu or 0)')
    parser.add_argument('--out-dir', default='results/evaluation', help='Evaluation output directory')
    args = parser.parse_args()

    if not os.path.exists(args.model):
        print(f'[ERROR] Model checkpoint not found: {args.model}', file=sys.stderr)
        return 1

    summary = inspect_dataset(args.dataset_dir)
    if summary[args.split]['annotated'] == 0:
        print(
            f'[BLOCKED] Cannot compute ground-truth mAP on split="{args.split}": '
            f'0 annotated images found (total images={summary[args.split]["total_images"]}).',
            file=sys.stderr,
        )
        return 2

    os.makedirs(args.out_dir, exist_ok=True)
    model = YOLO(args.model)
    metrics = model.val(
        data=args.data,
        split=args.split,
        imgsz=args.imgsz,
        conf=args.conf,
        device=args.device,
        project=args.out_dir,
        name=f'eval_{args.split}',
        exist_ok=True,
    )

    inf_ms = float(metrics.speed.get('inference', 0.0))
    fps = (1000.0 / inf_ms) if inf_ms > 0 else 0.0

    report = {
        'model': args.model,
        'split': args.split,
        'precision_box': float(metrics.box.mp),
        'recall_box': float(metrics.box.mr),
        'box_mAP50': float(metrics.box.map50),
        'box_mAP50_95': float(metrics.box.map),
        'precision_mask': float(metrics.seg.mp),
        'recall_mask': float(metrics.seg.mr),
        'mask_mAP50': float(metrics.seg.map50),
        'mask_mAP50_95': float(metrics.seg.map),
        'inference_ms_per_image': inf_ms,
        'fps': fps,
    }

    out_json = os.path.join(args.out_dir, f'metrics_{args.split}.json')
    with open(out_json, 'w', encoding='utf-8') as f:
        json.dump(report, f, indent=2)

    print('=== Evaluation Results ===')
    for k, v in report.items():
        print(f'  {k}: {v:.4f}' if isinstance(v, float) else f'  {k}: {v}')
    print(f'Saved metrics to {out_json}')
    return 0


if __name__ == '__main__':
    sys.exit(main())

