"""Camera input: low-latency frame grabbing and lens-distortion correction.

GoPro note (pitch, session 2): on a Mac, install GoPro's "GoPro Webcam" app,
connect the GoPro by USB, and start webcam mode. It then shows up as a normal
camera (try --camera 1 or 2). GoPro's wide lens bends straight lines, so
calibrate it once with scripts/calibrate_camera.py and pass the result here.

`LatestFrameCamera` reads frames on a background thread and always hands you
the newest one. Without this, OpenCV queues frames and your code processes
stale images, which adds lag (pitch target: under ~300 ms end to end).
"""

from __future__ import annotations

import threading
import time
from pathlib import Path
from typing import Optional

import cv2
import numpy as np


class Undistorter:
    """Applies a saved camera calibration (from scripts/calibrate_camera.py)."""

    def __init__(self, calib_path: str | Path, frame_size: tuple[int, int]):
        data = np.load(calib_path)
        K, dist = data["K"], data["dist"]
        calib_size = tuple(int(v) for v in data["size"])
        w, h = frame_size
        if calib_size != (w, h):
            # Scale the camera matrix if the resolution changed since calibration.
            sx, sy = w / calib_size[0], h / calib_size[1]
            K = K.copy()
            K[0, :] *= sx
            K[1, :] *= sy
        new_K, _ = cv2.getOptimalNewCameraMatrix(K, dist, (w, h), alpha=0)
        self.map1, self.map2 = cv2.initUndistortRectifyMap(K, dist, None, new_K, (w, h), cv2.CV_16SC2)

    def __call__(self, frame: np.ndarray) -> np.ndarray:
        return cv2.remap(frame, self.map1, self.map2, cv2.INTER_LINEAR)


class LatestFrameCamera:
    def __init__(self, index: int = 0, width: int = 1280, height: int = 720, fps: int = 60):
        self.cap = cv2.VideoCapture(index)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        self.cap.set(cv2.CAP_PROP_FPS, fps)
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)  # ignored by some backends, harmless
        if not self.cap.isOpened():
            raise RuntimeError(f"Could not open camera {index}. Try another index and check camera permissions.")
        self._frame: Optional[np.ndarray] = None
        self._stamp = 0.0
        self._seq = 0
        self._lock = threading.Lock()
        self._running = True
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def _loop(self) -> None:
        while self._running:
            ok, frame = self.cap.read()
            if not ok:
                time.sleep(0.01)
                continue
            with self._lock:
                self._frame, self._stamp = frame, time.monotonic()
                self._seq += 1

    def read(self, timeout: float = 2.0) -> tuple[Optional[np.ndarray], float, int]:
        """Return (frame, capture_time_monotonic, sequence_number) of the newest frame."""
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            with self._lock:
                if self._frame is not None:
                    return self._frame, self._stamp, self._seq
            time.sleep(0.005)
        return None, 0.0, 0

    @property
    def size(self) -> tuple[int, int]:
        return int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    def release(self) -> None:
        self._running = False
        self._thread.join(timeout=1.0)
        self.cap.release()
