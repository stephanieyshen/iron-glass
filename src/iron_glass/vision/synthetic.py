"""Synthetic test images: a fake soldering iron on a coloured mat.

Used by the tests, and handy for trying the pipeline before you have a camera
set up. Real images will be harder (glare, shadows, clutter), so treat passing
on synthetic data as "the code runs", not "the detector works".
"""

from __future__ import annotations

import cv2
import numpy as np


def make_iron_image(
    width: int = 640,
    height: int = 480,
    tip: tuple[int, int] = (420, 300),
    angle_deg: float = 210.0,
    shaft_len: int = 160,
    handle_len: int = 160,
    mat_bgr: tuple[int, int, int] = (140, 90, 30),  # blue silicone mat
    noise: float = 6.0,
    seed: int = 0,
) -> tuple[np.ndarray, tuple[int, int]]:
    """Draw an iron whose tip is at `tip`, pointing back along `angle_deg`.

    angle_deg is the direction from the tip toward the handle (image coords).
    Returns (image, tip_xy).
    """
    rng = np.random.default_rng(seed)
    img = np.full((height, width, 3), mat_bgr, np.uint8)

    d = np.array([np.cos(np.radians(angle_deg)), np.sin(np.radians(angle_deg))])
    n = np.array([-d[1], d[0]])
    t = np.array(tip, dtype=np.float64)

    # Metal shaft: tapered polygon from a point (tip) to ~14 px wide.
    shaft_end = t + d * shaft_len
    p_tip_l = t + n * 1.5
    p_tip_r = t - n * 1.5
    p_cone_l = t + d * 25 + n * 5
    p_cone_r = t + d * 25 - n * 5
    p_end_l = shaft_end + n * 7
    p_end_r = shaft_end - n * 7
    shaft = np.array([p_tip_l, p_cone_l, p_end_l, p_end_r, p_cone_r, p_tip_r], np.int32)
    cv2.fillPoly(img, [shaft], (185, 185, 190))
    # A specular highlight stripe down the shaft.
    cv2.line(img, tuple((t + d * 30 + n * 2).astype(int)), tuple((shaft_end + n * 3).astype(int)),
             (235, 235, 240), 2)

    # Dark rubber handle (should be ignored by the metal mask).
    h_end = shaft_end + d * handle_len
    handle = np.array([shaft_end + n * 14, h_end + n * 16, h_end - n * 16, shaft_end - n * 14], np.int32)
    cv2.fillPoly(img, [handle], (30, 30, 35))

    if noise > 0:
        img = np.clip(img.astype(np.float32) + rng.normal(0, noise, img.shape), 0, 255).astype(np.uint8)
    return img, (int(tip[0]), int(tip[1]))
