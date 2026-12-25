"""Thin wrapper around Ultralytics YOLO training.

Usage (from backend/, after prepare_rdd2022.py):
    python scripts/train.py --data ../datasets/rdd2022_yolo/data_japan_india_czech.yaml \
        --model yolov8n.pt --epochs 100 --imgsz 640 --name baseline

Then copy  runs/detect/<name>/weights/best.pt  to  backend/weights/baseline.pt
(or improved.pt) and restart the API.
"""
from __future__ import annotations

import argparse


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--model", default="yolov8n.pt", help="pretrained checkpoint to fine-tune")
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--name", default="baseline")
    ap.add_argument("--device", default=None, help="e.g. 0 for GPU, cpu")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    try:
        from ultralytics import YOLO
    except ImportError:
        raise SystemExit("ultralytics is not installed: pip install -r requirements-ml.txt")

    model = YOLO(args.model)
    model.train(data=args.data, epochs=args.epochs, imgsz=args.imgsz, batch=args.batch,
                name=args.name, device=args.device, seed=args.seed, deterministic=True)


if __name__ == "__main__":
    main()
