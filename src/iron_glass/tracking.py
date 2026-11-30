"""The Stage 1 tracking signal: where is the tip relative to the lens?

Per the pitch, session 3 moves the arm to shrink the *pixel gap* between the
iron tip and the lens-holder marker. This module turns one camera frame into
that gap. The arm controller (to be written) only needs `TrackingState.error`.

Tip source priority:
  1. classical / learned tip detector
  2. iron backup marker + calibrated offset (if the detector misses)
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Optional

import cv2
import numpy as np

from .vision.markers import IRON_ID, LENS_ID, Marker, MarkerDetector, draw_markers, tip_from_marker, tip_offset_from_marker
from .vision.tip_detector import TipDetection, TipDetector, TipTracker, draw_detection


@dataclass
class TrackingState:
    t: float                                  # time.monotonic() when the frame was processed
    tip: Optional[tuple[float, float]]        # smoothed tip, pixels
    tip_source: str                           # "detector", "iron_marker", "held", or "none"
    lens: Optional[tuple[float, float]]       # lens marker centre, pixels
    error: Optional[tuple[float, float]]      # tip - lens, pixels. Arm drives this to (0, 0).
    error_mm: Optional[float]                 # |error| in mm if lens marker size is known
    process_ms: float                         # time spent in this module for the frame
    detection: Optional[TipDetection] = None
    markers: Optional[dict[int, Marker]] = None


class TipLensTracker:
    def __init__(self, tip_detector: Optional[TipDetector] = None,
                 lens_marker_mm: Optional[float] = None, smoothing: float = 0.5):
        self.tip_detector = tip_detector or TipDetector()
        self.markers = MarkerDetector()
        self.smoother = TipTracker(alpha=smoothing)
        self.lens_marker_mm = lens_marker_mm
        self.iron_offset: Optional[np.ndarray] = None  # set by calibrate_iron_marker()

    def calibrate_iron_marker(self, frame_bgr: np.ndarray) -> bool:
        """Learn where the tip sits relative to the iron marker. Needs both visible."""
        det = self.tip_detector.detect(frame_bgr)
        mk = self.markers.detect(frame_bgr).get(IRON_ID)
        if det is None or mk is None:
            return False
        self.iron_offset = tip_offset_from_marker(mk, det.tip)
        return True

    def update(self, frame_bgr: np.ndarray) -> TrackingState:
        t0 = time.perf_counter()
        det = self.tip_detector.detect(frame_bgr)
        markers = self.markers.detect(frame_bgr)

        source = "none"
        if det is not None:
            source = "detector"
        elif self.iron_offset is not None and IRON_ID in markers:
            raw = tip_from_marker(markers[IRON_ID], self.iron_offset)
            det = TipDetection(tip=raw, back=raw, angle_deg=0.0, length_px=0.0, confidence=0.5,
                               bbox=(int(raw[0]), int(raw[1]), 1, 1),
                               contour=np.array([[[int(raw[0]), int(raw[1])]]], np.int32))
            source = "iron_marker"

        tip = self.smoother.update(det)
        if det is None and tip is not None:
            source = "held"

        lens = markers[LENS_ID].center if LENS_ID in markers else None
        error = error_mm = None
        if tip is not None and lens is not None:
            error = (tip[0] - lens[0], tip[1] - lens[1])
            if self.lens_marker_mm:
                px_per_mm = markers[LENS_ID].side_px / self.lens_marker_mm
                error_mm = float(np.hypot(*error) / px_per_mm)

        return TrackingState(
            t=time.monotonic(), tip=tip, tip_source=source, lens=lens, error=error,
            error_mm=error_mm, process_ms=(time.perf_counter() - t0) * 1000.0,
            detection=det if source == "detector" else None, markers=markers,
        )


def draw_state(frame_bgr: np.ndarray, s: TrackingState) -> np.ndarray:
    out = draw_detection(frame_bgr, s.detection, s.tip)
    draw_markers(out, s.markers or {})
    if s.tip is not None and s.lens is not None:
        a = tuple(map(int, s.lens))
        b = tuple(map(int, s.tip))
        cv2.line(out, a, b, (0, 255, 0), 2)
        txt = f"gap {np.hypot(*s.error):.0f}px"
        if s.error_mm is not None:
            txt += f" = {s.error_mm:.1f}mm"
        cv2.putText(out, txt, (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 3)
        cv2.putText(out, txt, (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 1)
    cv2.putText(out, f"tip: {s.tip_source}  {s.process_ms:.1f}ms", (10, 75),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    return out
