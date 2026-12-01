from types import SimpleNamespace

import pytest

from motion import (clamp, glide_steps, hold_stats, joint_limits, load_percent, status_flags,
                    sweep_targets, verdict)

# Calibration read off the real arm on 2026-12-01
CAL = {
    "shoulder_pan": SimpleNamespace(range_min=904, range_max=3089),
    "elbow_flex": SimpleNamespace(range_min=892, range_max=3098),
    "gripper": SimpleNamespace(range_min=2043, range_max=3515),
}


def test_limits_are_symmetric_degrees_inside_margin():
    lim = joint_limits(CAL, margin=5)
    lo, hi = lim["elbow_flex.pos"]
    assert lo == pytest.approx(-hi)
    assert hi == pytest.approx((3098 - 892) / 2 * 360 / 4095 - 5)
    assert lim["gripper.pos"] == (5, 95)


def test_clamp_never_pushes_past_home_when_home_is_outside_margin():
    assert clamp(110, -91, 91, home=96.4) == 96.4  # can't go further out
    assert clamp(86.4, -91, 91, home=96.4) == 86.4  # can come back in


def test_elbow_at_rest_still_gets_a_full_move():
    # The folded rest pose sits past the elbow's margin. The old +/- sweep clamped one side to zero.
    home, (lo, hi) = 96.4, joint_limits(CAL)["elbow_flex.pos"]
    targets = sweep_targets(home, lo, hi, 10)
    assert targets[0] == pytest.approx(86.4)  # first move goes toward the middle
    assert targets[1] == home and targets[3] == home
    assert targets[2] == home  # outward side is blocked, not overshot


def test_sweep_mid_range_goes_both_ways():
    assert sweep_targets(0, -90, 90, 10) == [10, 0, -10, 0]
    assert sweep_targets(20, -90, 90, 10) == [10, 20, 30, 20]


def test_gripper_closed_opens_first():
    assert sweep_targets(0.8, 5, 95, 10)[0] == pytest.approx(10.8)


def test_glide_is_slow_and_ends_on_target():
    steps = glide_steps({"a": 0.0, "b": 5.0}, {"a": 10.0, "b": 5.0}, speed=10, hz=50)
    assert len(steps) == 50  # 10 deg at 10 deg/s = 1 s
    assert steps[-1] == {"a": 10.0, "b": 5.0}
    assert max(abs(y["a"] - x["a"]) for x, y in zip(steps, steps[1:])) <= 10 / 50 + 1e-9


def test_glide_zero_distance_is_one_step():
    assert glide_steps({"a": 1.0}, {"a": 1.0}, 10, 50) == [{"a": 1.0}]


def test_hold_stats_detects_shaking():
    still = hold_stats(10, [10.0, 10.1, 10.0, 10.1])
    shaky = hold_stats(10, [8, 12, 8, 12, 8, 12])
    assert still["peak2peak"] < 0.2
    assert shaky["peak2peak"] == 4 and shaky["reversals"] == 4


@pytest.mark.parametrize("moved,asked,held,expected", [
    (0.3, -10, [96.3] * 5, "STUCK"),            # elbow symptom: commanded but didn't move
    (-10, -10, [86.4] * 5, "OK"),
    (-6, -10, [90.4] * 5, "MISSED"),
    (-10, -10, [84.4, 88.4] * 5, "SHAKY"),      # wrist symptom
])
def test_verdict(moved, asked, held, expected):
    assert verdict(moved, asked, hold_stats(86.4, held)) == expected


def test_load_and_status_decoding():
    assert load_percent(250) == 25.0
    assert load_percent(0x400 | 250) == -25.0
    assert status_flags(0) == []
    assert status_flags(0b100001) == ["voltage", "overload"]


def test_out_of_range_flags_elbow_past_its_stop():
    from motion import out_of_range
    lim = joint_limits(CAL, margin=0)
    pos = {"shoulder_pan.pos": 0.0, "elbow_flex.pos": 99.6, "gripper.pos": 2.0}
    assert set(out_of_range(pos, lim)) == {"elbow_flex.pos"}
    assert out_of_range(pos, lim, joints=["shoulder_pan"]) == {}


def test_stall_detector_matches_logged_elbow_jam():
    from motion import StallDetector
    s = StallDetector(samples=25)
    # numbers from the 2026-12-01 log: commanded 87, stuck at 99.2, load -82 %
    assert not any(s.update(87.05, 99.16, -82.4) for _ in range(24))
    assert s.update(87.05, 99.16, -82.4)


def test_stall_detector_ignores_normal_heavy_move():
    from motion import StallDetector
    s = StallDetector(samples=25)
    # wrist lifting the gripper: high load but tracking its command
    assert not any(s.update(-82.0, -82.5, 100.0) for _ in range(100))


class FakeBus:
    def __init__(self, present, goal):
        self.present, self.goal, self.torque, self.calls = present, goal, True, []

    def disable_torque(self):
        self.torque = False
        self.calls.append("disable")

    def sync_read(self, reg, normalize=True):
        assert reg == "Present_Position" and normalize is False
        return dict(self.present)

    def sync_write(self, reg, values, normalize=True):
        assert reg == "Goal_Position" and normalize is False
        assert not self.torque, "goal must be written with torque off"
        self.goal = dict(values)
        self.calls.append("write")


def test_sync_goals_removes_stale_goal_before_torque_on():
    pytest.importorskip("lerobot")
    from safe_robot import sync_goals_to_present
    # stale goals seen on 2026-12-01: elbow goal 142 deg away from where it rested
    bus = FakeBus(present={"elbow_flex": 3078, "shoulder_lift": 1163}, goal={"elbow_flex": 1467, "shoulder_lift": 1919})
    sync_goals_to_present(bus)
    assert bus.calls == ["disable", "write"]
    assert bus.goal == bus.present
