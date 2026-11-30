"""Classical (no machine learning) soldering iron tip detector.

How it works, step by step:
  1. Colour threshold in HSV space. A soldering tip and shaft are bare metal:
     low saturation, medium-to-high brightness. A coloured silicone mat
     (blue/green, the usual kind) has high saturation, so the metal pops out.
  2. Clean the mask with morphology (close small holes, remove speckles).
  3. Find blobs (contours). Keep ones that are big enough and *elongated*,
     because an iron is a long thin object.
  4. Run PCA on the best blob to get its long axis. The two ends of that axis
     are candidates for the tip.
  5. The tip is the *narrower* end (the shaft tapers to a point; the other end
     widens or runs into the handle).

This is a baseline. It is fast, needs no training data, and is easy to tune
with the live tool (scripts/live.py). Its weak points are lighting, shiny
reflections, and cluttered backgrounds. The trained detector in ml/ is the
upgrade path; this detector can pre-label data for it (scripts/auto_label.py).
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Optional

import cv2
import numpy as np


@dataclass
class TipDetectorConfig:
    # HSV range for "bare metal". OpenCV HSV: H 0-179, S 0-255, V 0-255.
    hsv_low: tuple[int, int, int] = (0, 0, 110)
    hsv_high: tuple[int, int, int] = (179, 70, 255)
    blur_ksize: int = 5            # Gaussian blur before thresholding (odd number)
    morph_ksize: int = 5           # kernel size for open/close cleanup
    min_area: int = 300            # px^2, ignore blobs smaller than this
    min_elongation: float = 2.5    # length / width of the blob's bounding box
    end_fraction: float = 0.2      # how much of each end to use when measuring width
    # Optional region of interest (x, y, w, h). Restrict search to the work area.
    roi: Optional[tuple[int, int, int, int]] = None

    def save(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(json.dumps(asdict(self), indent=2))

    @classmethod
    def load(cls, path: str | Path) -> "TipDetectorConfig":
        raw = json.loads(Path(path).read_text())
        for key in ("hsv_low", "hsv_high", "roi"):
            if raw.get(key) is not None:
                raw[key] = tuple(raw[key])
        return cls(**raw)


@dataclass
class TipDetection:
    tip: tuple[float, float]          # (x, y) pixel coordinates of the tip
    back: tuple[float, float]         # (x, y) other end of the shaft
    angle_deg: float                  # direction back -> tip, image coords (0 = +x, 90 = +y/down)
    length_px: float
    confidence: float                 # 0..1, rough heuristic, not a probability
    bbox: tuple[int, int, int, int]   # (x, y, w, h)
    contour: np.ndarray = field(repr=False)


class TipDetector:
    def __init__(self, config: Optional[TipDetectorConfig] = None):
        self.config = config or TipDetectorConfig()

    # ---- step 1 + 2: mask -------------------------------------------------
    def mask(self, frame_bgr: np.ndarray) -> np.ndarray:
        c = self.config
        img = frame_bgr
        if c.blur_ksize and c.blur_ksize > 1:
            k = c.blur_ksize | 1  # force odd
            img = cv2.GaussianBlur(img, (k, k), 0)
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        m = cv2.inRange(hsv, np.array(c.hsv_low, np.uint8), np.array(c.hsv_high, np.uint8))

        if c.roi is not None:
            x, y, w, h = c.roi
            roi_mask = np.zeros_like(m)
            roi_mask[y:y + h, x:x + w] = 255
            m = cv2.bitwise_and(m, roi_mask)

        if c.morph_ksize and c.morph_ksize > 1:
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (c.morph_ksize, c.morph_ksize))
            m = cv2.morphologyEx(m, cv2.MORPH_OPEN, kernel)
            m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, kernel)
        return m

    # ---- steps 3-5: find the tip -----------------------------------------
    def detect(self, frame_bgr: np.ndarray) -> Optional[TipDetection]:
        return self.detect_from_mask(self.mask(frame_bgr))

    def detect_from_mask(self, mask: np.ndarray) -> Optional[TipDetection]:
        c = self.config
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)

        best, best_score = None, 0.0
        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area < c.min_area:
                continue
            (_, _), (w, h), _ = cv2.minAreaRect(cnt)
            short, long_ = sorted((w, h))
            if short < 1:
                continue
            elongation = long_ / short
            if elongation < c.min_elongation:
                continue
            score = area * min(elongation, 10.0)
            if score > best_score:
                best, best_score = cnt, score

        if best is None:
            return None
        return self._analyse(best, mask)

    def _analyse(self, cnt: np.ndarray, mask: np.ndarray) -> TipDetection:
        c = self.config
        # Use all filled pixels of the blob (more stable than the outline alone).
        blob = np.zeros_like(mask)
        cv2.drawContours(blob, [cnt], -1, 255, thickness=cv2.FILLED)
        blob = cv2.bitwise_and(blob, mask)
        ys, xs = np.nonzero(blob)
        pts = np.column_stack([xs, ys]).astype(np.float32)
        if len(pts) < 10:
            pts = cnt.reshape(-1, 2).astype(np.float32)

        mean = pts.mean(axis=0)
        centered = pts - mean
        # PCA: first eigenvector of the covariance = long axis.
        cov = np.cov(centered, rowvar=False)
        eigvals, eigvecs = np.linalg.eigh(cov)
        axis = eigvecs[:, np.argmax(eigvals)]
        perp = np.array([-axis[1], axis[0]])

        along = centered @ axis
        across = centered @ perp
        lo, hi = float(along.min()), float(along.max())
        length = hi - lo
        band = max(length * c.end_fraction, 2.0)

        def width_near(end_value: float, sign: int) -> float:
            sel = (along <= end_value + band) if sign < 0 else (along >= end_value - band)
            if sel.sum() < 3:
                return 0.0
            a = across[sel]
            return float(np.percentile(a, 95) - np.percentile(a, 5))

        w_lo = width_near(lo, -1)
        w_hi = width_near(hi, +1)

        tip_is_hi = w_hi <= w_lo
        tip_val, back_val = (hi, lo) if tip_is_hi else (lo, hi)

        # Tip point: average of the outermost few pixels at the tip end (less jitter
        # than a single extreme pixel).
        tip_sel = np.abs(along - tip_val) <= max(1.5, length * 0.01)
        back_sel = np.abs(along - back_val) <= max(1.5, length * 0.01)
        tip = pts[tip_sel].mean(axis=0)
        back = pts[back_sel].mean(axis=0)

        d = tip - back
        angle = float(np.degrees(np.arctan2(d[1], d[0])))

        # Confidence: how clearly one end is narrower than the other.
        wide, narrow = max(w_lo, w_hi), min(w_lo, w_hi)
        taper = 1.0 - (narrow / wide) if wide > 0 else 0.0
        confidence = float(np.clip(taper * 2.0, 0.0, 1.0))

        x, y, w, h = cv2.boundingRect(cnt)
        return TipDetection(
            tip=(float(tip[0]), float(tip[1])),
            back=(float(back[0]), float(back[1])),
            angle_deg=angle,
            length_px=float(length),
            confidence=confidence,
            bbox=(int(x), int(y), int(w), int(h)),
            contour=cnt,
        )


class TipTracker:
    """Smooths detections across video frames (exponential moving average).

    Keeps the last good tip for a few frames if detection drops out, so the
    output does not flicker. alpha: 1.0 = no smoothing, 0.2 = heavy smoothing.
    """

    def __init__(self, alpha: float = 0.5, max_missed: int = 5):
        self.alpha = alpha
        self.max_missed = max_missed
        self.tip: Optional[np.ndarray] = None
        self.missed = 0

    def update(self, det: Optional[TipDetection]) -> Optional[tuple[float, float]]:
        if det is None:
            self.missed += 1
            if self.missed > self.max_missed:
                self.tip = None
            return None if self.tip is None else (float(self.tip[0]), float(self.tip[1]))
        self.missed = 0
        new = np.array(det.tip, dtype=np.float64)
        self.tip = new if self.tip is None else self.alpha * new + (1 - self.alpha) * self.tip
        return float(self.tip[0]), float(self.tip[1])


def draw_detection(frame_bgr: np.ndarray, det: Optional[TipDetection],
                   smoothed: Optional[tuple[float, float]] = None) -> np.ndarray:
    """Return a copy of the frame with the detection drawn on it."""
    out = frame_bgr.copy()
    if det is not None:
        cv2.drawContours(out, [det.contour], -1, (0, 255, 255), 1)
        bx, by = map(int, det.back)
        tx, ty = map(int, det.tip)
        cv2.arrowedLine(out, (bx, by), (tx, ty), (255, 0, 255), 2, tipLength=0.08)
        cv2.circle(out, (tx, ty), 8, (0, 0, 255), 2)
        label = f"tip ({tx},{ty})  conf {det.confidence:.2f}  {det.angle_deg:.0f}deg"
        cv2.putText(out, label, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 3)
        cv2.putText(out, label, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
    else:
        cv2.putText(out, "no tip found", (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
    if smoothed is not None:
        cv2.drawMarker(out, (int(smoothed[0]), int(smoothed[1])), (0, 255, 0),
                       cv2.MARKER_CROSS, 18, 2)
    return out
