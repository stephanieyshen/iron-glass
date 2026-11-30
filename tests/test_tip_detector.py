import numpy as np
import pytest

from iron_glass.vision import TipDetector, TipDetectorConfig, TipTracker
from iron_glass.vision.synthetic import make_iron_image


@pytest.mark.parametrize("angle", [0, 45, 90, 135, 180, 210, 270, 330])
def test_finds_tip_at_any_rotation(angle):
    img, true_tip = make_iron_image(width=800, height=800, tip=(400, 400), angle_deg=angle, seed=angle)
    det = TipDetector().detect(img)
    assert det is not None, "no detection"
    err = np.hypot(det.tip[0] - true_tip[0], det.tip[1] - true_tip[1])
    assert err < 8, f"tip off by {err:.1f}px at angle {angle}"
    # Detected direction (back -> tip) should be opposite to the handle direction.
    expected = (angle + 180) % 360
    diff = abs((det.angle_deg - expected + 180) % 360 - 180)
    assert diff < 10


def test_empty_mat_returns_none():
    img = np.full((480, 640, 3), (140, 90, 30), np.uint8)
    assert TipDetector().detect(img) is None


def test_roi_excludes_iron():
    img, _ = make_iron_image(tip=(420, 300), angle_deg=210)
    det = TipDetector(TipDetectorConfig(roi=(0, 0, 100, 100))).detect(img)
    assert det is None


def test_config_roundtrip(tmp_path):
    cfg = TipDetectorConfig(hsv_low=(1, 2, 3), roi=(10, 20, 30, 40))
    p = tmp_path / "cfg.json"
    cfg.save(p)
    assert TipDetectorConfig.load(p) == cfg


def test_tracker_holds_through_short_dropout():
    img, _ = make_iron_image()
    det = TipDetector().detect(img)
    tr = TipTracker(max_missed=2)
    assert tr.update(det) is not None
    assert tr.update(None) is not None
    assert tr.update(None) is not None
    assert tr.update(None) is None
