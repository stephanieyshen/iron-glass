"""Train a small learned detector for the soldering tip (YOLO pose, 1 keypoint).

Why: the classical detector in src/ breaks under glare, shadows and clutter.
A small trained model handles those once it has seen a few hundred real images.

Setup (one time, big download because it installs PyTorch):
    pip install -r requirements-ml.txt

Data: data/yolo/ in YOLO pose format. Easiest path:
    1. python scripts/live.py            -> press s to save 200-500 varied frames
    2. python scripts/auto_label.py data/raw
    3. fix labels in CVAT / Label Studio / Roboflow (export as "YOLO pose")

Train (Apple Silicon uses the GPU via --device mps):
    python ml/train_pose.py --epochs 100 --device mps

Try the trained model live:
    python ml/train_pose.py --predict runs/pose/train/weights/best.pt --source 0
"""

from __future__ import annotations

import argparse
from pathlib import Path

HERE = Path(__file__).resolve().parent


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="yolo11n-pose.pt", help="starting weights (n = smallest/fastest)")
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--device", default=None, help="mps (Apple GPU), cpu, or 0 (NVIDIA)")
    ap.add_argument("--predict", help="path to trained weights: run inference instead of training")
    ap.add_argument("--source", default="0", help="for --predict: camera index, image, or folder")
    args = ap.parse_args()

    from ultralytics import YOLO  # imported here so the rest of the repo works without it

    if args.predict:
        model = YOLO(args.predict)
        source = int(args.source) if args.source.isdigit() else args.source
        for r in model.predict(source=source, stream=True, show=True, device=args.device):
            if r.keypoints is not None and len(r.keypoints.xy):
                print("tip:", r.keypoints.xy[0][0].tolist())
        return

    # Ultralytics resolves a relative "path:" against its own datasets folder, so
    # write a copy of data.yaml with an absolute path to this repo's data/yolo.
    import yaml

    cfg = yaml.safe_load((HERE / "data.yaml").read_text())
    cfg["path"] = str((HERE.parent / "data" / "yolo").resolve())
    resolved = HERE.parent / "data" / "yolo" / "data.resolved.yaml"
    resolved.parent.mkdir(parents=True, exist_ok=True)
    resolved.write_text(yaml.safe_dump(cfg))

    model = YOLO(args.model)
    model.train(data=str(resolved), epochs=args.epochs, imgsz=args.imgsz, device=args.device)


if __name__ == "__main__":
    main()
