"""Live tracking: soldering tip, lens-holder marker, and the gap between them.

This is the session 2 deliverable from the pitch: "stable tip and lens-marker
coordinates in live video, with measured latency." The green line is the
tip-to-lens gap that the arm will drive to zero in session 3.

Run:  python scripts/live.py                       (default camera)
      python scripts/live.py --camera 1             (GoPro / USB camera)
      python scripts/live.py --lens-mm 30 --log     (show gap in mm, log CSV)

Windows:
  "iron-glass"  camera view. Red circle = detected tip, green cross = smoothed tip,
                blue box = lens marker, orange box = iron backup marker.
  "mask"        what the tip detector thinks is metal (white). Tune until only the iron tip/shaft is white.
  "tuning"      sliders for the tip detector

Keys:
  s   save the raw frame to data/raw/  (training data for the learned detector)
  p   save slider settings to config/tip_detector.json
  i   calibrate the iron backup marker (hold the iron still with tip and marker both visible)
  r   drag a region of interest (Enter to confirm)      x   clear it
  q   quit

Camera permission on a Mac: if the window is black, allow VS Code / Terminal in
System Settings > Privacy & Security > Camera, then quit and reopen it.
"""

from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from iron_glass.tracking import TipLensTracker, draw_state  # noqa: E402
from iron_glass.vision import TipDetector, TipDetectorConfig  # noqa: E402
from iron_glass.vision.camera import LatestFrameCamera, Undistorter  # noqa: E402

CONFIG_PATH = ROOT / "config" / "tip_detector.json"
CALIB_PATH = ROOT / "config" / "camera_calib.npz"
RAW_DIR = ROOT / "data" / "raw"
LOG_DIR = ROOT / "out" / "logs"
TUNE = "tuning"


def build_sliders(cfg: TipDetectorConfig) -> None:
    cv2.namedWindow(TUNE, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(TUNE, 420, 320)
    noop = lambda _v: None  # noqa: E731
    for name, val, mx in [
        ("H low", cfg.hsv_low[0], 179), ("H high", cfg.hsv_high[0], 179),
        ("S low", cfg.hsv_low[1], 255), ("S high", cfg.hsv_high[1], 255),
        ("V low", cfg.hsv_low[2], 255), ("V high", cfg.hsv_high[2], 255),
        ("min area", cfg.min_area, 5000),
        ("elong x10", int(cfg.min_elongation * 10), 100),
        ("morph", cfg.morph_ksize, 21),
    ]:
        cv2.createTrackbar(name, TUNE, int(val), mx, noop)


def read_sliders(cfg: TipDetectorConfig) -> None:
    g = lambda n: cv2.getTrackbarPos(n, TUNE)  # noqa: E731
    cfg.hsv_low = (g("H low"), g("S low"), g("V low"))
    cfg.hsv_high = (g("H high"), g("S high"), g("V high"))
    cfg.min_area = g("min area")
    cfg.min_elongation = max(1.0, g("elong x10") / 10.0)
    cfg.morph_ksize = g("morph")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--camera", type=int, default=0, help="camera index (0 = built-in)")
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--height", type=int, default=720)
    ap.add_argument("--lens-mm", type=float, default=None,
                    help="printed side length of the lens marker in mm (shows the gap in mm)")
    ap.add_argument("--no-undistort", action="store_true", help="ignore config/camera_calib.npz")
    ap.add_argument("--log", action="store_true", help="write a CSV of tip/lens/gap per frame to out/logs/")
    args = ap.parse_args()

    cfg = TipDetectorConfig.load(CONFIG_PATH) if CONFIG_PATH.exists() else TipDetectorConfig()
    detector = TipDetector(cfg)
    tracker = TipLensTracker(detector, lens_marker_mm=args.lens_mm)

    cam = LatestFrameCamera(args.camera, args.width, args.height)
    first, _, _ = cam.read()
    if first is None:
        sys.exit("Camera gave no frames. Check the index (--camera) and camera permissions.")
    h, w = first.shape[:2]
    undistort = None
    if CALIB_PATH.exists() and not args.no_undistort:
        undistort = Undistorter(CALIB_PATH, (w, h))
        print(f"Using lens calibration from {CALIB_PATH.relative_to(ROOT)}")

    log_writer = log_file = None
    if args.log:
        LOG_DIR.mkdir(parents=True, exist_ok=True)
        log_path = LOG_DIR / f"track_{time.strftime('%Y%m%d_%H%M%S')}.csv"
        log_file = open(log_path, "w", newline="")
        log_writer = csv.writer(log_file)
        log_writer.writerow(["t", "tip_x", "tip_y", "tip_source", "lens_x", "lens_y",
                             "err_x", "err_y", "err_mm", "frame_age_ms", "process_ms"])
        print(f"Logging to {log_path.relative_to(ROOT)}")

    build_sliders(cfg)
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    fps, t_prev, last_seq = 0.0, time.monotonic(), -1

    while True:
        frame, stamp, seq = cam.read()
        if frame is None:
            continue
        if seq == last_seq:          # no new frame yet; don't reprocess the same one
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
            continue
        last_seq = seq
        if undistort is not None:
            frame = undistort(frame)

        read_sliders(cfg)
        state = tracker.update(frame)
        age_ms = (state.t - stamp) * 1000.0  # capture -> result, inside this program

        view = draw_state(frame, state)
        if cfg.roi is not None:
            x, y, rw, rh = cfg.roi
            cv2.rectangle(view, (x, y), (x + rw, y + rh), (255, 200, 0), 1)
        now = time.monotonic()
        fps = 0.9 * fps + 0.1 * (1.0 / max(now - t_prev, 1e-6))
        t_prev = now
        cv2.putText(view, f"{fps:.0f} fps  frame age {age_ms:.0f} ms", (10, view.shape[0] - 12),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

        cv2.imshow("iron-glass", view)
        cv2.imshow("mask", detector.mask(frame))

        if log_writer is not None:
            f = lambda v: "" if v is None else f"{v:.1f}"  # noqa: E731
            tip, lens, err = state.tip or (None, None), state.lens or (None, None), state.error or (None, None)
            log_writer.writerow([f"{state.t:.4f}", f(tip[0]), f(tip[1]), state.tip_source, f(lens[0]), f(lens[1]),
                                 f(err[0]), f(err[1]), f(state.error_mm), f"{age_ms:.1f}", f"{state.process_ms:.1f}"])

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        if key == ord("s"):
            p = RAW_DIR / f"frame_{time.strftime('%Y%m%d_%H%M%S')}_{seq:06d}.jpg"
            cv2.imwrite(str(p), frame)
            print(f"saved {p.relative_to(ROOT)}")
        if key == ord("p"):
            cfg.save(CONFIG_PATH)
            print(f"saved settings to {CONFIG_PATH.relative_to(ROOT)}")
        if key == ord("i"):
            ok = tracker.calibrate_iron_marker(frame)
            print("iron marker calibrated" if ok else "need both the tip and the iron marker (id 1) visible")
        if key == ord("r"):
            x, y, rw, rh = cv2.selectROI("iron-glass", frame, showCrosshair=False)
            if rw > 0 and rh > 0:
                cfg.roi = (int(x), int(y), int(rw), int(rh))
        if key == ord("x"):
            cfg.roi = None

    if log_file:
        log_file.close()
    cam.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
