"""Bootstrap a training set: use the classical detector to pre-label images.

Writes YOLO *pose* labels (one box + one keypoint = the tip) so you can train
the learned detector in ml/. These labels are a starting point. Open them in a
labelling tool (CVAT, Label Studio, or Roboflow), fix the wrong ones, and
delete images where the detector failed badly. Correcting is much faster than
labelling from scratch.

Run:  python scripts/auto_label.py data/raw/ --val 0.2

Output layout (matches ml/data.yaml):
  data/yolo/images/{train,val}/*.jpg
  data/yolo/labels/{train,val}/*.txt   ->  "0 cx cy w h tip_x tip_y 2" (all normalised 0-1)
"""

from __future__ import annotations

import argparse
import random
import shutil
import sys
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from iron_glass.vision import TipDetector, TipDetectorConfig  # noqa: E402

CONFIG_PATH = ROOT / "config" / "tip_detector.json"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("src", help="folder of raw images (e.g. data/raw)")
    ap.add_argument("--out", default=str(ROOT / "data" / "yolo"))
    ap.add_argument("--val", type=float, default=0.2, help="fraction of images for validation")
    ap.add_argument("--min-conf", type=float, default=0.3, help="skip detections below this")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    files = sorted(p for p in Path(args.src).iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
    if not files:
        sys.exit(f"No images in {args.src}. Capture some with scripts/live.py (press s).")

    random.Random(args.seed).shuffle(files)
    n_val = int(len(files) * args.val)
    out = Path(args.out)

    cfg = TipDetectorConfig.load(CONFIG_PATH) if CONFIG_PATH.exists() else TipDetectorConfig()
    det = TipDetector(cfg)
    kept = skipped = 0

    for i, f in enumerate(files):
        split = "val" if i < n_val else "train"
        img = cv2.imread(str(f))
        if img is None:
            continue
        h, w = img.shape[:2]
        d = det.detect(img)
        if d is None or d.confidence < args.min_conf:
            skipped += 1
            continue
        bx, by, bw, bh = d.bbox
        pad = 6  # small margin so the tip is never on the box edge
        bx, by = max(0, bx - pad), max(0, by - pad)
        bw, bh = min(w - bx, bw + 2 * pad), min(h - by, bh + 2 * pad)
        cx, cy = (bx + bw / 2) / w, (by + bh / 2) / h
        line = f"0 {cx:.6f} {cy:.6f} {bw / w:.6f} {bh / h:.6f} {d.tip[0] / w:.6f} {d.tip[1] / h:.6f} 2\n"

        (out / "images" / split).mkdir(parents=True, exist_ok=True)
        (out / "labels" / split).mkdir(parents=True, exist_ok=True)
        shutil.copy2(f, out / "images" / split / f.name)
        (out / "labels" / split / f"{f.stem}.txt").write_text(line)
        kept += 1

    print(f"Labelled {kept} images, skipped {skipped} (no/low-confidence detection). Output: {out}")
    print("Next: review and fix labels in a labelling tool, then run ml/train_pose.py")


if __name__ == "__main__":
    main()
