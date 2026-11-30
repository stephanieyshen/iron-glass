import cv2
import numpy as np

from iron_glass.tracking import TipLensTracker
from iron_glass.vision.markers import IRON_ID, LENS_ID, MarkerDetector, tip_from_marker, tip_offset_from_marker
from iron_glass.vision.synthetic import make_iron_image


def paste_marker(img, marker_id, top_left, side=80):
    m = MarkerDetector().render(marker_id, side)
    pad = side // 5
    m = cv2.copyMakeBorder(m, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=255)
    x, y = top_left
    img[y:y + m.shape[0], x:x + m.shape[1]] = cv2.cvtColor(m, cv2.COLOR_GRAY2BGR)
    return (x + m.shape[1] / 2, y + m.shape[0] / 2)


def test_marker_detection_finds_lens_and_iron():
    img = np.full((480, 640, 3), 200, np.uint8)
    c0 = paste_marker(img, LENS_ID, (50, 50))
    c1 = paste_marker(img, IRON_ID, (400, 300))
    found = MarkerDetector().detect(img)
    assert set(found) == {LENS_ID, IRON_ID}
    assert np.hypot(found[LENS_ID].center[0] - c0[0], found[LENS_ID].center[1] - c0[1]) < 2
    assert np.hypot(found[IRON_ID].center[0] - c1[0], found[IRON_ID].center[1] - c1[1]) < 2


def test_tip_offset_roundtrip():
    img = np.full((480, 640, 3), 200, np.uint8)
    paste_marker(img, IRON_ID, (200, 200))
    m = MarkerDetector().detect(img)[IRON_ID]
    tip = (420.0, 150.0)
    off = tip_offset_from_marker(m, tip)
    back = tip_from_marker(m, off)
    assert np.hypot(back[0] - tip[0], back[1] - tip[1]) < 1e-6


def test_gap_between_tip_and_lens():
    img, true_tip = make_iron_image(tip=(420, 300), angle_deg=210)
    lens = paste_marker(img, LENS_ID, (480, 40), side=60)
    tr = TipLensTracker(lens_marker_mm=30.0, smoothing=1.0)
    s = tr.update(img)
    assert s.tip_source == "detector"
    assert s.lens is not None and np.hypot(s.lens[0] - lens[0], s.lens[1] - lens[1]) < 2
    ex, ey = true_tip[0] - lens[0], true_tip[1] - lens[1]
    assert np.hypot(s.error[0] - ex, s.error[1] - ey) < 8
    # 60 px marker = 30 mm  ->  2 px/mm
    assert abs(s.error_mm - np.hypot(ex, ey) / 2.0) < 5


def test_iron_marker_backup_when_tip_lost():
    img, true_tip = make_iron_image(tip=(420, 300), angle_deg=210)
    paste_marker(img, IRON_ID, (40, 360), side=60)
    tr = TipLensTracker(smoothing=1.0)
    assert tr.calibrate_iron_marker(img)

    # Hide the tip (paint the shaft area over with mat colour); marker remains.
    blind = img.copy()
    cv2.rectangle(blind, (230, 180), (460, 330), (140, 90, 30), -1)
    tr2 = TipLensTracker(smoothing=1.0)
    tr2.iron_offset = tr.iron_offset
    s = tr2.update(blind)
    assert s.tip_source == "iron_marker"
    assert np.hypot(s.tip[0] - true_tip[0], s.tip[1] - true_tip[1]) < 8
