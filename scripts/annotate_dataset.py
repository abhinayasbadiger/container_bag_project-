#!/usr/bin/env python3
"""
Dataset Annotation Validator and CVAT Preparation Helper.

Checks image/label parity across train/val/test splits, validates YOLO
instance segmentation polygon format (class_id == 0, >= 3 points, even
coordinate count, normalized [0, 1] values, non-empty files), and reports
exact unannotated images that require manual CVAT polygon annotation.
"""

import argparse
import os
import sys
from typing import Dict, List, Tuple


IMAGE_EXTS = {'.jpg', '.jpeg', '.png', '.bmp'}


def validate_label_file(label_path: str, expected_class: int = 0) -> Tuple[bool, int, List[str]]:
    """Validate one YOLO segmentation label file. Returns (ok, num_instances, errors)."""
    errors: List[str] = []
    if not os.path.exists(label_path):
        return False, 0, ['missing label file']

    with open(label_path, 'r', encoding='utf-8') as f:
        lines = [ln.strip() for ln in f.readlines() if ln.strip()]

    if not lines:
        return False, 0, ['empty label file']

    for line_idx, line in enumerate(lines, start=1):
        parts = line.split()
        if len(parts) < 7:
            errors.append(f'line {line_idx}: expected >=7 tokens (class + >=3 xy pairs), got {len(parts)}')
            continue
        try:
            cls_id = int(parts[0])
        except ValueError:
            errors.append(f'line {line_idx}: invalid class id "{parts[0]}"')
            continue

        if cls_id != expected_class:
            errors.append(f'line {line_idx}: unexpected class id {cls_id} (expected {expected_class})')

        coords = parts[1:]
        if len(coords) % 2 != 0:
            errors.append(f'line {line_idx}: odd number of polygon coordinates ({len(coords)})')
            continue

        for c_idx, val_str in enumerate(coords):
            try:
                val = float(val_str)
            except ValueError:
                errors.append(f'line {line_idx}: non-float coordinate "{val_str}"')
                break
            if not (0.0 <= val <= 1.0):
                errors.append(f'line {line_idx}: coordinate[{c_idx}]={val} out of [0, 1]')
                break

    return len(errors) == 0, len(lines), errors


def inspect_dataset(dataset_root: str) -> Dict[str, Dict[str, object]]:
    """Inspect all splits and return summary statistics."""
    summary: Dict[str, Dict[str, object]] = {}
    for split in ('train', 'val', 'test'):
        img_dir = os.path.join(dataset_root, 'images', split)
        lbl_dir = os.path.join(dataset_root, 'labels', split)
        os.makedirs(img_dir, exist_ok=True)
        os.makedirs(lbl_dir, exist_ok=True)

        images = sorted(
            fn for fn in os.listdir(img_dir)
            if os.path.splitext(fn)[1].lower() in IMAGE_EXTS
        )
        annotated = []
        missing = []
        invalid: List[Tuple[str, List[str]]] = []
        total_instances = 0

        for img_name in images:
            stem = os.path.splitext(img_name)[0]
            lbl_path = os.path.join(lbl_dir, f'{stem}.txt')
            if not os.path.exists(lbl_path):
                missing.append(img_name)
                continue
            ok, n_inst, errs = validate_label_file(lbl_path)
            if ok:
                annotated.append(img_name)
                total_instances += n_inst
            else:
                invalid.append((img_name, errs))

        summary[split] = {
            'total_images': len(images),
            'annotated': len(annotated),
            'missing_labels': missing,
            'invalid_labels': invalid,
            'total_instances': total_instances,
        }
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description='Validate YOLO-Seg dataset and report CVAT annotation status')
    parser.add_argument('--dataset', default='dataset', help='Dataset root directory')
    parser.add_argument('--strict', action='store_true', help='Exit non-zero if any labels are missing or invalid')
    args = parser.parse_args()

    summary = inspect_dataset(args.dataset)
    total_imgs = 0
    total_missing = 0
    total_invalid = 0

    print('=== Dataset Annotation Status ===')
    for split, info in summary.items():
        n_img = info['total_images']
        n_ann = info['annotated']
        n_miss = len(info['missing_labels'])
        n_inv = len(info['invalid_labels'])
        n_inst = info['total_instances']
        total_imgs += n_img
        total_missing += n_miss
        total_invalid += n_inv
        print(
            f'[{split:5s}] images={n_img:3d} | annotated={n_ann:3d} | '
            f'missing={n_miss:3d} | invalid={n_inv:3d} | instances={n_inst}'
        )
        if n_inv > 0:
            for img_name, errs in info['invalid_labels'][:10]:
                print(f'   INVALID {img_name}: {"; ".join(errs)}')

    print(f'Total images: {total_imgs} | Missing labels: {total_missing} | Invalid labels: {total_invalid}')
    if total_missing > 0:
        print('\nCVAT Workflow:')
        print('1. Create a CVAT task with 1 label: "bag" (polygon shape).')
        print('2. Upload images from dataset/images/{train,val,test}.')
        print('3. Draw separate polygons around each visible bag (visible region only if occluded).')
        print('4. Export annotations as "Ultralytics YOLO Segmentation 1.0" into dataset/labels/{train,val,test}.')
        print('5. Re-run this script with --strict to verify 0 missing and 0 invalid labels.')

    if args.strict and (total_missing > 0 or total_invalid > 0):
        return 1
    return 0


if __name__ == '__main__':
    sys.exit(main())

