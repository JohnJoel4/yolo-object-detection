#!/usr/bin/env python3
"""Run pretrained YOLOv8 Nano object detection on a local image.

Example:
    python src/yolo_detect.py images/street.jpg
    python src/yolo_detect.py images/street.jpg --confidence 0.5 --output results/street-detected.jpg
"""

from __future__ import annotations

import argparse
from pathlib import Path

from ultralytics import YOLO


DEFAULT_MODEL = "yolov8n.pt"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run pretrained YOLOv8 Nano object detection on an image."
    )
    parser.add_argument("image", type=Path, help="Path to the input image.")
    parser.add_argument(
        "--confidence",
        type=float,
        default=0.25,
        help="Minimum detection confidence, between 0 and 1 (default: 0.25).",
    )
    parser.add_argument(
        "--iou",
        type=float,
        default=0.70,
        help="NMS IoU threshold, between 0 and 1 (default: 0.70).",
    )
    parser.add_argument(
        "--model",
        default=DEFAULT_MODEL,
        help=f"Ultralytics model checkpoint (default: {DEFAULT_MODEL}).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional path for the annotated output image.",
    )
    return parser.parse_args()


def validate_args(args: argparse.Namespace) -> None:
    if not args.image.is_file():
        raise FileNotFoundError(f"Input image does not exist: {args.image}")
    if not 0.0 <= args.confidence <= 1.0:
        raise ValueError("--confidence must be between 0 and 1.")
    if not 0.0 <= args.iou <= 1.0:
        raise ValueError("--iou must be between 0 and 1.")


def main() -> int:
    args = parse_args()
    validate_args(args)

    model = YOLO(args.model)
    result = model.predict(
        source=str(args.image),
        conf=args.confidence,
        iou=args.iou,
        verbose=False,
    )[0]

    detections = result.boxes
    print(f"Model: {args.model}")
    print(f"Input: {args.image}")
    print(f"Detections: {len(detections)}")
    print("-" * 72)

    for index, box in enumerate(detections, start=1):
        class_id = int(box.cls[0])
        class_name = model.names[class_id]
        confidence = float(box.conf[0])
        x1, y1, x2, y2 = (float(value) for value in box.xyxy[0].tolist())
        print(
            f"{index:>2}. {class_name:<18} "
            f"confidence={confidence:.3f} "
            f"box=({x1:.1f}, {y1:.1f}, {x2:.1f}, {y2:.1f})"
        )

    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        annotated_bgr = result.plot()
        # Ultralytics returns BGR, which OpenCV writes directly.
        import cv2

        if not cv2.imwrite(str(args.output), annotated_bgr):
            raise RuntimeError(f"Could not write output image: {args.output}")
        print(f"Annotated image saved to: {args.output}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
