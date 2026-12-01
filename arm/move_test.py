"""Small, slow test move for the SO-101 follower arm.

What it does:
  1. Connects to the arm (it must already be calibrated, see arm/README.md).
  2. Reads where every joint is right now and remembers that as "home".
  3. Nudges a few joints one at a time by a small amount, slowly, and back.
  4. Returns to home and lets go (torque off).

The shoulder lift joint is left alone on purpose: it carries the weight of the
whole arm, so it is the joint most likely to swing hard if something is wrong.

Run it from the arm/ folder:
    source .venv/bin/activate
    python move_test.py --port /dev/tty.usbmodemXXXX

Press Ctrl+C at any time: the arm glides back to where it started, then lets go.
"""

import argparse
import time

from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig

ROBOT_ID = "iron_glass_follower"  # names the calibration file; keep it the same everywhere

# Joint name -> how far to move each way. Degrees, except the gripper (0 = closed, 100 = open).
MOVES = {
    "shoulder_pan": 50.0,
    "elbow_flex": 50.0,
    "wrist_flex": 50.0,
    "wrist_roll": 50.0,
    "gripper": 50.0,
}

SPEED_DEG_PER_S = 30.0  # slow on purpose
LOOP_HZ = 50
MAX_STEP_PER_COMMAND = 5.0  # LeRobot clips any single command that jumps further than this


def glide(robot, start: dict, target: dict, speed: float = SPEED_DEG_PER_S) -> dict:
    """Move every joint in a straight line from start to target at a gentle, constant speed."""
    biggest_change = max(abs(target[k] - start[k]) for k in target)
    steps = max(1, int(biggest_change / speed * LOOP_HZ))
    current = dict(start)
    for i in range(1, steps + 1):
        frac = i / steps
        current = {k: start[k] + (target[k] - start[k]) * frac for k in target}
        robot.send_action(current)
        time.sleep(1.0 / LOOP_HZ)
    return current


LIMIT_MARGIN = 5.0  # stay this far (deg, or gripper %) inside each calibrated end stop


def joint_limits(robot) -> dict:
    """Safe (low, high) per joint, in the same units as the actions, from the calibration."""
    limits = {}
    for name, cal in robot.bus.calibration.items():
        if name == "gripper":
            lo, hi = 0.0, 100.0
        else:
            half = (cal.range_max - cal.range_min) / 2 * 360 / 4095
            lo, hi = -half, half
        limits[f"{name}.pos"] = (lo + LIMIT_MARGIN, hi - LIMIT_MARGIN)
    return limits


def read_positions(robot) -> dict:
    obs = robot.get_observation()
    return {k: v for k, v in obs.items() if k.endswith(".pos")}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--port", required=True, help="serial port from lerobot-find-port, e.g. /dev/tty.usbmodem585A0076841")
    parser.add_argument("--yes", action="store_true", help="skip the 'press Enter to start' prompt")
    args = parser.parse_args()

    config = SO101FollowerConfig(port=args.port, id=ROBOT_ID, max_relative_target=MAX_STEP_PER_COMMAND)
    robot = SO101Follower(config)
    robot.connect(calibrate=False)
    if not robot.is_calibrated:
        robot.disconnect()
        raise SystemExit("The arm is not calibrated yet. Run the calibrate step in arm/README.md first.")

    home = read_positions(robot)
    limits = joint_limits(robot)
    print("Current joint positions (this is 'home'):")
    for k, v in home.items():
        print(f"  {k:20s} {v:7.1f}")

    if not args.yes:
        input("\nClear the area around the arm, keep a hand near the power plug, then press Enter to start...")

    current = dict(home)
    try:
        for joint, amount in MOVES.items():
            key = f"{joint}.pos"
            print(f"Moving {joint} by +/-{amount:g}")
            for offset in (amount, -amount, 0.0):
                target = dict(home)
                lo, hi = limits[key]
                # never push toward an end stop; if home is already near one, that side is skipped
                target[key] = min(max(home[key] + offset, min(lo, home[key])), max(hi, home[key]))
                current = glide(robot, current, target)
                time.sleep(0.3)
        print("Done. Arm is back home.")
    except KeyboardInterrupt:
        print("\nStopped. Gliding back home...")
        current = glide(robot, read_positions(robot), home)
    finally:
        robot.disconnect()  # turns torque off, so the arm goes limp
        print("Disconnected, torque off.")


if __name__ == "__main__":
    main()
