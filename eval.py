from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from ultralytics import YOLO
from ultralytics.utils.torch_utils import get_flops


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate an Ultralytics detection checkpoint."
    )

    # Checkpoint is the only required positional argument.
    parser.add_argument(
        "--checkpoint",
        type=Path,
        help="Path to the trained checkpoint, for example runs/detect/train/weights/best.pt.",
    )

    parser.add_argument(
        "--data",
        default="license_plate_brazil.yaml",
        help="Path to the dataset YAML file.",
    )
    parser.add_argument(
        "--split",
        choices=("train", "val", "test"),
        default="val",
        help="Dataset split used for evaluation.",
    )
    parser.add_argument(
        "--batch",
        type=int,
        default=16,
        help="Validation batch size.",
    )
    parser.add_argument(
        "--imgsz",
        type=int,
        default=128,
        help="Validation image size.",
    )
    parser.add_argument(
        "--device",
        default="0",
        help='Inference device, for example "0", "0,1", or "cpu".',
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=8,
        help="Number of dataloader workers.",
    )
    parser.add_argument(
        "--project",
        default="/home/huycq/MicroCharNet/runs/val",
        help="Optional directory for Ultralytics validation results.",
    )
    parser.add_argument(
        "--name",
        default="microcharnet",
        help="Optional validation run name.",
    )
    parser.add_argument(
        "--no-fuse",
        action="store_true",
        help="Do not fuse convolution and batch-normalization layers before validation.",
    )
    parser.add_argument(
        "--no-end2end",
        action="store_true",
        help="Set end2end=False during validation.",
    )

    return parser.parse_args()

def main():
    args = parse_args()
    model = YOLO(str(args.checkpoint))
    if not args.no_fuse:
        print("Fusing model layers...")
        model.fuse()
    validation_args: dict[str, Any] = {
        "data": args.data,
        "split": args.split,
        "batch": args.batch,
        "imgsz": args.imgsz,
        "device": args.device,
        "workers": args.workers,
        "end2end": not args.no_end2end,
        "name" : args.name,
        "project" : args.project
    }
    print("Running validation...")
    metrics = model.val(**validation_args)
    flops = get_flops(model.model, imgsz=128)
    print(f"FLOPs: {flops} GFLOPs")

    print(f"mAP50: {metrics.box.map50:.4f}")
    print(f"mAP50-95: {metrics.box.map:.4f}")
    print(f"Precision: {metrics.box.mp:.4f}")
    print(f"Recall: {metrics.box.mr:.4f}")



if __name__ == "__main__":
    main()
