"""Run the tip detector on image files and save annotated copies.

Run:  python scripts/detect_images.py data/raw/            (a folder)
      python scripts/detect_images.py photo1.jpg photo2.jpg
      python scripts/detect_images.py --demo                 (make + run on synthetic images)

Annotated images go to out/ and a CSV of tip coordinates to out/detections.csv.
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from iron_glass.vision import TipDetector, TipDetectorConfig, draw_detection  # noqa: E402
from iron_glass.vision.synthetic import make_iron_image  # noqa: E402

CONFIG_PATH = ROOT / "config" / "tip_detector.json"
IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp"}


def collect(paths: list[str]) -> list[Path]:
    files: list[Path] = []
    for p in map(Path, paths):
        if p.is_dir():
            files += sorted(f for f in p.iterdir() if f.suffix.lower() in IMG_EXT)
        elif p.suffix.lower() in IMG_EXT:
            files.append(p)
    return files


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("inputs", nargs="*", help="image files or folders")
    ap.add_argument("--out", default=str(ROOT / "out"))
    ap.add_argument("--demo", action="store_true", help="generate synthetic images and run on them")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    if args.demo:
        demo_dir = out / "demo_inputs"
        demo_dir.mkdir(exist_ok=True)
        for i, angle in enumerate([20, 135, 210, 300]):
            img, _ = make_iron_image(tip=(320, 240), angle_deg=angle, seed=i)
            cv2.imwrite(str(demo_dir / f"synthetic_{angle:03d}.png"), img)
        args.inputs = [str(demo_dir)]

    files = collect(args.inputs)
    if not files:
        sys.exit("No images found. Pass image files/folders, or use --demo.")

    cfg = TipDetectorConfig.load(CONFIG_PATH) if CONFIG_PATH.exists() else TipDetectorConfig()
    detector = TipDetector(cfg)

    found = 0
    with open(out / "detections.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["file", "tip_x", "tip_y", "angle_deg", "confidence"])
        for f in files:
            img = cv2.imread(str(f))
            if img is None:
                print(f"skip (unreadable): {f}")
                continue
            det = detector.detect(img)
            cv2.imwrite(str(out / f"{f.stem}_det.jpg"), draw_detection(img, det))
            if det:
                found += 1
                w.writerow([f.name, f"{det.tip[0]:.1f}", f"{det.tip[1]:.1f}",
                            f"{det.angle_deg:.1f}", f"{det.confidence:.2f}"])
                print(f"{f.name}: tip at ({det.tip[0]:.0f}, {det.tip[1]:.0f}), conf {det.confidence:.2f}")
            else:
                w.writerow([f.name, "", "", "", ""])
                print(f"{f.name}: no tip found")

    print(f"\n{found}/{len(files)} images had a tip. Annotated images in {out}")


if __name__ == "__main__":
    main()
