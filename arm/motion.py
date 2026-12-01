"""Pure motion helpers for the SO-101 scripts. No LeRobot import, so it is easy to unit test.

Units match LeRobot's SO-101 actions: degrees for the body joints (0 = middle of the calibrated
range), 0..100 for the gripper. Keys look like "elbow_flex.pos".
"""

from __future__ import annotations

import statistics

TICKS_PER_TURN = 4095  # STS3215 resolution - 1, as used by LeRobot's degree conversion
LIMIT_MARGIN = 5.0


def joint_limits(calibration: dict, margin: float = LIMIT_MARGIN) -> dict[str, tuple[float, float]]:
    """Safe (low, high) per joint from LeRobot MotorCalibration objects (need range_min, range_max)."""
    limits = {}
    for name, cal in calibration.items():
        if name == "gripper":
            lo, hi = 0.0, 100.0
        else:
            half = (cal.range_max - cal.range_min) / 2 * 360 / TICKS_PER_TURN
            lo, hi = -half, half
        limits[f"{name}.pos"] = (lo + margin, hi - margin)
    return limits


def clamp(value: float, lo: float, hi: float, home: float) -> float:
    """Clamp into [lo, hi], but never further outward than home (home may already sit past a margin)."""
    return min(max(value, min(lo, home)), max(hi, home))


def sweep_targets(home: float, lo: float, hi: float, amplitude: float) -> list[float]:
    """Targets for one joint: first toward the middle of its range, back, then the other way, back.

    Starting toward the middle means a joint resting near an end stop (like the elbow in the folded
    rest pose) still gets a full-size move instead of being clamped to nothing.
    """
    centre = (lo + hi) / 2
    d = 1.0 if centre >= home else -1.0
    return [
        clamp(home + d * amplitude, lo, hi, home),
        home,
        clamp(home - d * amplitude, lo, hi, home),
        home,
    ]


def glide_steps(start: dict, target: dict, speed: float, hz: float) -> list[dict]:
    """Waypoints from start to target in a straight line at `speed` units/s, sampled at `hz`."""
    biggest = max((abs(target[k] - start[k]) for k in target), default=0.0)
    n = max(1, round(biggest / speed * hz))
    return [{k: start[k] + (target[k] - start[k]) * i / n for k in target} for i in range(1, n + 1)]


def hold_stats(commanded: float, measured: list[float]) -> dict:
    """How well a joint holds a still target: steady error and shaking.

    error:      mean(measured) - commanded
    peak2peak:  max - min while holding (shaking shows up here)
    reversals:  how many times the motion changes direction (a buzzing joint flips a lot)
    """
    if not measured:
        return {"error": float("nan"), "peak2peak": float("nan"), "reversals": 0}
    diffs = [b - a for a, b in zip(measured, measured[1:]) if abs(b - a) > 1e-9]
    reversals = sum(1 for a, b in zip(diffs, diffs[1:]) if (a > 0) != (b > 0))
    return {
        "error": statistics.fmean(measured) - commanded,
        "peak2peak": max(measured) - min(measured),
        "reversals": reversals,
    }


def verdict(moved_by: float, asked: float, hold: dict, tol: float = 2.0, shake_tol: float = 1.0) -> str:
    """One-word result for a single move."""
    if abs(asked) > tol and abs(moved_by) < 0.25 * abs(asked):
        return "STUCK"
    if abs(hold["error"]) > tol:
        return "MISSED"
    if hold["peak2peak"] > shake_tol:
        return "SHAKY"
    return "OK"


def load_percent(raw: int) -> float:
    """Feetech Present_Load: bits 0-9 magnitude in 0.1 %, bit 10 direction. Returns signed percent."""
    mag = (raw & 0x3FF) / 10.0
    return -mag if raw & 0x400 else mag


STATUS_BITS = {0: "voltage", 1: "angle sensor", 2: "overheat", 3: "overcurrent", 5: "overload"}


def status_flags(raw: int) -> list[str]:
    return [name for bit, name in STATUS_BITS.items() if raw & (1 << bit)]


def out_of_range(positions: dict, limits: dict, joints=None, tol: float = 0.0) -> dict[str, float]:
    """Joints sitting outside their calibrated range (use joint_limits(..., margin=0)).

    A joint parked past its end stop is usually wedged against the frame, so moving it is unsafe.
    """
    bad = {}
    for key, (lo, hi) in limits.items():
        if joints is not None and key.removesuffix(".pos") not in joints:
            continue
        v = positions[key]
        if v < lo - tol or v > hi + tol:
            bad[key] = v
    return bad


class StallDetector:
    """Flags a joint that pushes hard but stays far from its command for a while (jammed or blocked)."""

    def __init__(self, load_limit: float = 60.0, error_limit: float = 3.0, samples: int = 25):
        self.load_limit, self.error_limit, self.samples = load_limit, error_limit, samples
        self.count = 0

    def update(self, commanded: float, measured: float, load: float) -> bool:
        if abs(load) >= self.load_limit and abs(measured - commanded) >= self.error_limit:
            self.count += 1
        else:
            self.count = 0
        return self.count >= self.samples
