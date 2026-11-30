"""Printed ArUco markers: one on the lens holder, one on the iron as a backup.

From the pitch (session 2 + 3):
  * The camera tracks a marker on the lens holder and the arm drives the
    pixel gap between the tip and that marker to zero. That cancels the
    camera-to-lens offset, so no full hand-eye calibration is needed.
  * A high-contrast marker on the iron is the backup when the tip detector
    loses the tip (glare, poor light).

ArUco markers are black/white squares that OpenCV finds very reliably and
cheaply. Print them with scripts/make_markers.py.

Default IDs (DICT_4X4_50):  LENS_ID = 0,  IRON_ID = 1
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import cv2
import numpy as np

LENS_ID = 0
IRON_ID = 1
DICTIONARY = cv2.aruco.DICT_4X4_50


@dataclass
class Marker:
    id: int
    corners: np.ndarray  # (4, 2) float32, clockwise from top-left of the printed marker

    @property
    def center(self) -> tuple[float, float]:
        c = self.corners.mean(axis=0)
        return float(c[0]), float(c[1])

    @property
    def side_px(self) -> float:
        """Average side length in pixels (useful for pixels -> mm: side_px / side_mm)."""
        d = np.linalg.norm(np.roll(self.corners, -1, axis=0) - self.corners, axis=1)
        return float(d.mean())


class MarkerDetector:
    def __init__(self, dictionary: int = DICTIONARY):
        self._dict = cv2.aruco.getPredefinedDictionary(dictionary)
        params = cv2.aruco.DetectorParameters()
        params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
        self._det = cv2.aruco.ArucoDetector(self._dict, params)

    def detect(self, frame_bgr: np.ndarray) -> dict[int, Marker]:
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY) if frame_bgr.ndim == 3 else frame_bgr
        corners, ids, _ = self._det.detectMarkers(gray)
        out: dict[int, Marker] = {}
        if ids is None:
            return out
        for c, i in zip(corners, ids.flatten()):
            out[int(i)] = Marker(int(i), c.reshape(4, 2).astype(np.float32))
        return out

    def render(self, marker_id: int, side_px: int = 400) -> np.ndarray:
        return cv2.aruco.generateImageMarker(self._dict, marker_id, side_px)


def _marker_frame(m: Marker) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Origin and unit axes of a marker in image coordinates (scaled by marker size)."""
    tl, tr, br, bl = m.corners
    origin = m.corners.mean(axis=0)
    x_axis = ((tr - tl) + (br - bl)) / 2.0  # one marker-width along its x
    y_axis = ((bl - tl) + (br - tr)) / 2.0
    return origin, x_axis, y_axis


def tip_offset_from_marker(m: Marker, tip_xy: tuple[float, float]) -> np.ndarray:
    """Express the tip position in the iron marker's own frame (in marker widths).

    Call this once while both the marker and the tip are visible. The offset
    stays the same as the iron moves and rotates (in the image plane), so it
    lets the marker stand in for the tip when the tip detector fails.
    """
    origin, x_axis, y_axis = _marker_frame(m)
    basis = np.column_stack([x_axis, y_axis])
    return np.linalg.solve(basis, np.asarray(tip_xy, np.float64) - origin)


def tip_from_marker(m: Marker, offset: np.ndarray) -> tuple[float, float]:
    origin, x_axis, y_axis = _marker_frame(m)
    p = origin + offset[0] * x_axis + offset[1] * y_axis
    return float(p[0]), float(p[1])


def draw_markers(frame_bgr: np.ndarray, markers: dict[int, Marker]) -> np.ndarray:
    out = frame_bgr
    for m in markers.values():
        pts = m.corners.astype(np.int32).reshape(-1, 1, 2)
        color = (255, 160, 0) if m.id == LENS_ID else (0, 200, 255)
        cv2.polylines(out, [pts], True, color, 2)
        name = "lens" if m.id == LENS_ID else ("iron" if m.id == IRON_ID else f"id {m.id}")
        cx, cy = map(int, m.center)
        cv2.putText(out, name, (cx + 6, cy - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
    return out
