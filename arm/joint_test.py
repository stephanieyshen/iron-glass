"""Per-joint motion test for the SO-101 follower, with a pass/fail report and a CSV log.

For each joint, one at a time: move toward the middle of its range, back, the other way, back.
After each move it holds still for a moment and measures:
  - did the joint actually get there (STUCK / MISSED)
  - does it shake while holding (SHAKY)
  - how hard the motor is working (load %)

    python joint_test.py --port /dev/tty.usbmodemXXXX
    python joint_test.py --port ... --joints elbow_flex wrist_flex --amplitude 15
    python joint_test.py --port ... --joints wrist_flex --p 10        # try a softer gain for shaking

Shoulder lift is skipped unless you add --joints shoulder_lift explicitly.
Ctrl+C glides back to the start pose, then turns torque off (the arm goes limp).
"""

import argparse
import csv
import time
from datetime import datetime
from pathlib import Path

from safe_robot import connect_safely

from motion import (StallDetector, glide_steps, hold_stats, joint_limits, load_percent, out_of_range,
                    sweep_targets, verdict)

DEFAULT_JOINTS = ["shoulder_pan", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]
ALL_JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]
HZ = 50
HOLD_S = 1.5
RUNAWAY_DEG = 15.0  # a joint this far from its command is falling or running away: stop at once
OUT_DIR = Path(__file__).resolve().parent.parent / "out" / "arm"  # out/ is gitignored


class Stalled(Exception):
    pass


class Logger:
    def __init__(self, robot, path: Path):
        self.robot = robot
        self.t0 = time.monotonic()
        self.f = path.open("w", newline="")
        self.w = csv.writer(self.f)
        names = list(robot.bus.motors)
        self.w.writerow(["t", "phase", "joint"] + [f"cmd_{n}" for n in names] + [f"pos_{n}" for n in names]
                        + [f"load_{n}" for n in names])
        self.names = names

    def sample(self, phase: str, joint: str, cmd: dict) -> dict:
        pos = self.robot.bus.sync_read("Present_Position")
        load = self.robot.bus.sync_read("Present_Load", normalize=False)
        self.w.writerow([f"{time.monotonic() - self.t0:.3f}", phase, joint]
                        + [f"{cmd[f'{n}.pos']:.2f}" for n in self.names]
                        + [f"{pos[n]:.2f}" for n in self.names]
                        + [f"{load_percent(load[n]):.1f}" for n in self.names])
        return {"pos": pos, "load": {n: load_percent(load[n]) for n in self.names}}

    def close(self):
        self.f.close()


def run_move(robot, log: Logger, joint: str, current: dict, target: dict, speed: float):
    """Glide to target, then hold. Returns (new current command, measurements during hold, peak load)."""
    peak_load = 0.0
    stall = StallDetector()
    key = f"{joint}.pos"
    for wp in glide_steps(current, target, speed, HZ):
        t = time.monotonic()
        robot.send_action(wp)
        s = log.sample("move", joint, wp)
        peak_load = max(peak_load, abs(s["load"][joint]))
        if abs(s["pos"][joint] - wp[key]) > RUNAWAY_DEG or stall.update(wp[key], s["pos"][joint], s["load"][joint]):
            raise Stalled(s["pos"][joint], s["load"][joint])
        time.sleep(max(0.0, 1 / HZ - (time.monotonic() - t)))
    held = []
    for _ in range(int(HOLD_S * HZ)):
        t = time.monotonic()
        robot.send_action(target)
        s = log.sample("hold", joint, target)
        held.append(s["pos"][joint])
        peak_load = max(peak_load, abs(s["load"][joint]))
        if abs(s["pos"][joint] - target[key]) > RUNAWAY_DEG or stall.update(target[key], s["pos"][joint], s["load"][joint]):
            raise Stalled(s["pos"][joint], s["load"][joint])
        time.sleep(max(0.0, 1 / HZ - (time.monotonic() - t)))
    return dict(target), held, peak_load


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--port", required=True)
    p.add_argument("--joints", nargs="+", choices=ALL_JOINTS, default=DEFAULT_JOINTS)
    p.add_argument("--amplitude", type=float, default=10.0, help="deg (gripper: %%), max 30")
    p.add_argument("--speed", type=float, default=10.0, help="deg/s, max 30")
    p.add_argument("--p", type=int, default=16, help="position P gain written at connect (LeRobot default 16)")
    p.add_argument("--d", type=int, default=32, help="position D gain written at connect (LeRobot default 32)")
    p.add_argument("--yes", action="store_true", help="skip the 'press Enter' prompt")
    args = p.parse_args()
    amplitude = min(abs(args.amplitude), 30.0)
    speed = min(abs(args.speed), 30.0)

    robot = connect_safely(args.port, max_relative_target=5.0,
                                 position_p_coefficient=args.p, position_d_coefficient=args.d)

    home = {k: v for k, v in robot.get_observation().items() if k.endswith(".pos")}
    limits = joint_limits(robot.bus.calibration)
    wedged = out_of_range(home, joint_limits(robot.bus.calibration, margin=0), joints=args.joints, tol=0.0)
    if wedged:
        robot.disconnect()
        for key, v in wedged.items():
            print(f"{key.removesuffix('.pos')} is at {v:.1f}, past the end of its calibrated range.")
        raise SystemExit("It is probably pressed against a stop. With power on but this script stopped, the arm is\n"
                         "limp: move that joint by hand a little toward the middle of its range, then run again.")
    print(f"Testing {', '.join(args.joints)} by {amplitude:g} at {speed:g}/s (P={args.p}, D={args.d})")
    if not args.yes:
        input("Clear the area, hand near the power plug, then press Enter...")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    csv_path = OUT_DIR / f"joint_test_{datetime.now():%Y%m%d_%H%M%S}.csv"
    log = Logger(robot, csv_path)
    results = []
    current = dict(home)
    try:
        for joint in args.joints:
            key = f"{joint}.pos"
            lo, hi = limits[key]
            print(f"\n{joint}: start {home[key]:.1f}, safe range [{lo:.1f}, {hi:.1f}]")
            for goal in sweep_targets(home[key], lo, hi, amplitude):
                before = robot.bus.sync_read("Present_Position")[joint]
                target = dict(home)
                target[key] = goal
                try:
                    current, held, peak = run_move(robot, log, joint, current, target, speed)
                except Stalled as e:
                    pos, load = e.args
                    # stop pushing: command every joint to where it is right now
                    now = {k: v for k, v in robot.get_observation().items() if k.endswith(".pos")}
                    robot.send_action(now)
                    current, home[key] = now, now[key]
                    results.append((joint, goal, goal - before, pos - before, {}, abs(load), "STALLED"))
                    print(f"  -> {goal:7.1f}  STALLED at {pos:.1f} pushing {load:+.0f}% "
                          f"(moved {pos - before:+.1f}). Stopped this joint.")
                    break
                asked = goal - before
                moved = (sum(held) / len(held)) - before if held else 0.0
                stats = hold_stats(goal, held)
                v = verdict(moved, asked, stats)
                results.append((joint, goal, asked, moved, stats, peak, v))
                print(f"  -> {goal:7.1f}  asked {asked:+6.1f}  moved {moved:+6.1f}  "
                      f"err {stats['error']:+5.1f}  shake {stats['peak2peak']:4.1f} ({stats['reversals']} flips)  "
                      f"load {peak:5.1f}%  {v}")
    except KeyboardInterrupt:
        print("\nStopped. Gliding back home...")
        now = {k: v for k, v in robot.get_observation().items() if k.endswith(".pos")}
        for wp in glide_steps(now, home, speed, HZ):
            robot.send_action(wp)
            time.sleep(1 / HZ)
    finally:
        log.close()
        robot.disconnect()

    print("\nSummary")
    for joint in dict.fromkeys(r[0] for r in results):
        vs = [r[6] for r in results if r[0] == joint]
        bad = sorted(set(vs) - {"OK"})
        print(f"  {joint:14s} {'OK' if not bad else ', '.join(bad)}")
    print(f"Log: {csv_path}")


if __name__ == "__main__":
    main()
