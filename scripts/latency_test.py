"""Measure camera latency ("glass to glass"): is the GoPro fast enough?

Pitch, session 2: measure GoPro latency; fall back to a USB camera if it is
too slow. Stage 1 target is under ~300 ms total tracking lag, and the camera
is usually the biggest piece of that.

How it works: a window flips between black and white. Point the camera at
that window (fill most of the camera view with it). The script times how
long it takes the camera to *see* each flip. That is display + camera +
USB + driver delay, which is what the arm will actually experience.

Run:  python scripts/latency_test.py --camera 1 --trials 20

Tips: turn screen brightness up, turn off GoPro HyperSmooth (stabilisation
adds delay), and compare 1080p vs 720p and different camera indexes.
"""

from __future__ import annotations

import argparse
import statistics
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from iron_glass.vision.camera import LatestFrameCamera  # noqa: E402


def mean_brightness(frame: np.ndarray) -> float:
    h, w = frame.shape[:2]
    roi = frame[h // 4: 3 * h // 4, w // 4: 3 * w // 4]  # centre of the view
    return float(cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY).mean())


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--height", type=int, default=720)
    ap.add_argument("--trials", type=int, default=20)
    args = ap.parse_args()

    cam = LatestFrameCamera(args.camera, args.width, args.height)
    flash = "flash (point camera here)"
    cv2.namedWindow(flash, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(flash, 800, 600)
    black = np.zeros((600, 800, 3), np.uint8)
    white = np.full((600, 800, 3), 255, np.uint8)

    def show(img: np.ndarray, secs: float) -> None:
        end = time.monotonic() + secs
        cv2.imshow(flash, img)
        while time.monotonic() < end:
            cv2.waitKey(1)

    print("Aim the camera at the flashing window. Starting in 3 s...")
    show(black, 3.0)

    # Learn black/white levels as the camera sees them.
    frame, _, _ = cam.read()
    dark = mean_brightness(frame)
    show(white, 1.0)
    frame, _, _ = cam.read()
    bright = mean_brightness(frame)
    if bright - dark < 30:
        sys.exit(f"Camera barely sees the flash (dark {dark:.0f}, bright {bright:.0f}). "
                 "Point it straight at the window and raise screen brightness.")
    threshold = (dark + bright) / 2
    print(f"levels: dark {dark:.0f}, bright {bright:.0f}")

    results: list[float] = []
    for i in range(args.trials):
        show(black, 0.8)
        cv2.imshow(flash, white)
        cv2.waitKey(1)                       # the flip is requested here
        t_flip = time.monotonic()
        _, _, seq = cam.read()
        seen = None
        while time.monotonic() - t_flip < 2.0:
            cv2.waitKey(1)
            frame, stamp, s = cam.read()
            if s != seq and stamp > t_flip and mean_brightness(frame) > threshold:
                seen = stamp
                break
            seq = s
        if seen is None:
            print(f"trial {i + 1}: missed")
            continue
        ms = (seen - t_flip) * 1000
        results.append(ms)
        print(f"trial {i + 1}: {ms:.0f} ms")

    cam.release()
    cv2.destroyAllWindows()
    if not results:
        sys.exit("No flips detected.")
    print(f"\nLatency over {len(results)} trials: median {statistics.median(results):.0f} ms, "
          f"min {min(results):.0f}, max {max(results):.0f}")
    print("Includes screen refresh (~10-20 ms). Under ~150 ms leaves room for processing and arm motion "
          "inside the 300 ms Stage 1 budget.")


if __name__ == "__main__":
    main()
