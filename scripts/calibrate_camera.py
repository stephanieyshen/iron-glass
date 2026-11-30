"""Correct lens distortion (GoPro wide-angle) with a printed checkerboard.

Pitch, session 2: "correct lens distortion". Do this once per camera +
resolution + lens mode. Result goes to config/camera_calib.npz, which
live.py picks up automatically.

1. Print a checkerboard. The default expects 9x6 *inner corners* (a 10x7
   square board), e.g. https://github.com/opencv/opencv/blob/4.x/doc/pattern.png
   Tape it flat to something rigid.
2. Run:  python scripts/calibrate_camera.py --camera 1
3. Hold the board at different angles, distances, and in every corner of the
   frame (the edges are where the GoPro distorts most). Press SPACE to grab a
   view when the corners are drawn in colour. Grab 15-25 views.
4. Press c to calibrate. A reprojection error under ~0.5 px is good, under 1 px is usable.

Or calibrate from saved photos:  python scripts/calibrate_camera.py --images path/to/folder
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "config" / "camera_calib.npz"


def find_corners(gray: np.ndarray, pattern: tuple[int, int]):
    ok, corners = cv2.findChessboardCorners(
        gray, pattern, cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE | cv2.CALIB_CB_FAST_CHECK)
    if not ok:
        return None
    crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
    return cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), crit)


def calibrate(views: list[np.ndarray], pattern: tuple[int, int], square_mm: float, size: tuple[int, int]) -> None:
    objp = np.zeros((pattern[0] * pattern[1], 3), np.float32)
    objp[:, :2] = np.mgrid[0:pattern[0], 0:pattern[1]].T.reshape(-1, 2) * square_mm
    rms, K, dist, _, _ = cv2.calibrateCamera([objp] * len(views), views, size, None, None)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    np.savez(OUT, K=K, dist=dist, size=np.array(size), rms=rms)
    print(f"\nReprojection error: {rms:.3f} px  ({len(views)} views, {size[0]}x{size[1]})")
    print(f"Saved {OUT.relative_to(ROOT)}. live.py will now undistort automatically.")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--images", help="folder of checkerboard photos instead of a live camera")
    ap.add_argument("--cols", type=int, default=9, help="inner corners per row")
    ap.add_argument("--rows", type=int, default=6, help="inner corners per column")
    ap.add_argument("--square-mm", type=float, default=25.0, help="checker square size (only affects units)")
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--height", type=int, default=720)
    args = ap.parse_args()
    pattern = (args.cols, args.rows)

    if args.images:
        views, size = [], None
        for p in sorted(Path(args.images).iterdir()):
            img = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
            if img is None:
                continue
            size = (img.shape[1], img.shape[0])
            c = find_corners(img, pattern)
            print(f"{p.name}: {'ok' if c is not None else 'no board found'}")
            if c is not None:
                views.append(c)
        if len(views) < 8:
            sys.exit(f"Only {len(views)} usable images; need at least 8 (15+ is better).")
        calibrate(views, pattern, args.square_mm, size)
        return

    cap = cv2.VideoCapture(args.camera)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
    views: list[np.ndarray] = []
    size = None
    print("SPACE = grab view, c = calibrate, q = quit")
    while True:
        ok, frame = cap.read()
        if not ok:
            continue
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        size = (gray.shape[1], gray.shape[0])
        corners = find_corners(gray, pattern)
        view = frame.copy()
        if corners is not None:
            cv2.drawChessboardCorners(view, pattern, corners, True)
        cv2.putText(view, f"views: {len(views)}  (SPACE grab, c calibrate, q quit)", (10, 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        cv2.imshow("calibrate", view)
        key = cv2.waitKey(1) & 0xFF
        if key == ord(" ") and corners is not None:
            views.append(corners)
            print(f"grabbed view {len(views)}")
        elif key == ord("c"):
            if len(views) < 8:
                print("Grab at least 8 views first (15+ is better).")
                continue
            calibrate(views, pattern, args.square_mm, size)
            break
        elif key == ord("q"):
            break
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
