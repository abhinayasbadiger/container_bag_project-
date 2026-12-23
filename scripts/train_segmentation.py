#!/usr/bin/env python3
"""
YOLOv8-Seg Training Script for Container Bag Instance Segmentation.

Checks PyTorch/CUDA availability, validates that YOLO segmentation labels
exist for the dataset, runs Ultralytics YOLOv8-Seg training, verifies that
the resulting checkpoint loads cleanly, and copies best.pt to models/best.pt.
"""

import argparse
import os
import shutil
import sys

import torch
from ultralytics import YOLO

from annotate_dataset import inspect_dataset


def select_device_and_batch(requested_device: str, requested_batch: int) -> tuple[str, int]:
    """Select compute device and sensible default batch size."""
    cuda_ok = torch.cuda.is_available()
    if requested_device == 'auto':
        device = '0' if cuda_ok else 'cpu'
    else:
        device = requested_device

    if requested_batch > 0:
        batch = requested_batch
    else:
        batch = 16 if (device != 'cpu' and cuda_ok) else 4

    print(
        f'Environment: torch={torch.__version__} | cuda_available={cuda_ok} | '
        f'selected_device={device} | batch_size={batch}'
    )
    if device == 'cpu':
        print(
            '[INFO] Running on CPU. Training will be slower than GPU; '
            'using smaller batch size to fit system memory.'
        )
    return device, batch


def main() -> int:
    parser = argparse.ArgumentParser(description='Train YOLOv8-Seg on container bag dataset')
    parser.add_argument('--model', default='yolov8n-seg.pt', help='Starting checkpoint')
    parser.add_argument('--data', default='dataset/bag_dataset.yaml', help='Dataset YAML path')
    parser.add_argument('--dataset-dir', default='dataset', help='Dataset root for label pre-check')
    parser.add_argument('--epochs', type=int, default=50, help='Number of training epochs')
    parser.add_argument('--imgsz', type=int, default=640, help='Input image size')
    parser.add_argument('--batch', type=int, default=0, help='Batch size (0=auto)')
    parser.add_argument('--device', default='auto', help='Device: auto, cpu, or GPU index (e.g. 0)')
    parser.add_argument('--project', default='results/training', help='Training output project dir')
    parser.add_argument('--name', default='bag_seg', help='Run name')
    parser.add_argument('--workers', type=int, default=4, help='Dataloader worker threads')
    parser.add_argument('--optimizer', default='auto', help='Optimizer (auto, SGD, AdamW)')
    parser.add_argument('--lr0', type=float, default=0.01, help='Initial learning rate (used when optimizer != auto)')
    parser.add_argument('--patience', type=int, default=15, help='Early stopping patience')
    parser.add_argument('--output-model', default='models/best.pt', help='Destination for best.pt')
    args = parser.parse_args()

    # Pre-check annotations so we never train on empty/missing labels silently
    summary = inspect_dataset(args.dataset_dir)
    train_ann = summary['train']['annotated']
    val_ann = summary['val']['annotated']
    if train_ann == 0 or val_ann == 0:
        print(
            f'[BLOCKED] Cannot train custom YOLOv8-Seg model: '
            f'train annotated={train_ann}/{summary["train"]["total_images"]}, '
            f'val annotated={val_ann}/{summary["val"]["total_images"]}.',
            file=sys.stderr,
        )
        print(
            'Please annotate the images in CVAT (class 0: bag, polygon masks) '
            'and export YOLO Segmentation 1.0 labels into dataset/labels/{train,val,test}.',
            file=sys.stderr,
        )
        return 2

    device, batch = select_device_and_batch(args.device, args.batch)

    model = YOLO(args.model)
    train_kwargs = dict(
        data=args.data,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=batch,
        device=device,
        project=args.project,
        name=args.name,
        workers=args.workers,
        optimizer=args.optimizer,
        patience=args.patience,
        exist_ok=True,
        plots=True,
    )
    if args.optimizer != 'auto':
        train_kwargs['lr0'] = args.lr0
    results = model.train(**train_kwargs)

    save_dir = str(getattr(results, 'save_dir', os.path.join(args.project, args.name)))
    best_ckpt = os.path.join(save_dir, 'weights', 'best.pt')
    if not os.path.exists(best_ckpt):
        alt_ckpt = os.path.join(args.project, args.name, 'weights', 'best.pt')
        if os.path.exists(alt_ckpt):
            best_ckpt = alt_ckpt
        else:
            print(f'[ERROR] Expected checkpoint not found at {best_ckpt} or {alt_ckpt}', file=sys.stderr)
            return 1

    os.makedirs(os.path.dirname(args.output_model) or '.', exist_ok=True)
    shutil.copy2(best_ckpt, args.output_model)

    # Verify the exported checkpoint loads cleanly
    loaded = YOLO(args.output_model)
    print(f'Verified trained checkpoint loads cleanly: {args.output_model} (names={loaded.names})')
    if hasattr(results, 'results_dict'):
        print('Training summary metrics:', results.results_dict)
    return 0


if __name__ == '__main__':
    sys.exit(main())

