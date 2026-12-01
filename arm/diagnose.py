"""Read-only health check for the SO-101 follower. Nothing moves; torque is left as it is.

    python diagnose.py --port /dev/tty.usbmodemXXXX

Prints, per motor: whether it answers, supply voltage, temperature, load, error flags,
position relative to its calibrated limits, and its PID / torque settings.
"""

import argparse

from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig

from motion import joint_limits, load_percent, status_flags

ROBOT_ID = "iron_glass_follower"


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--port", required=True)
    p.add_argument("--watch", action="store_true",
                   help="turn torque off and print live joint angles while you move the arm by hand (Ctrl+C to quit)")
    args = p.parse_args()

    robot = SO101Follower(SO101FollowerConfig(port=args.port, id=ROBOT_ID))
    bus = robot.bus
    bus.connect(handshake=False)
    if args.watch:
        import time
        bus.disable_torque()  # make sure the arm is free to move by hand
        print("Torque off. Move the arm by hand; Ctrl+C to quit.")
        try:
            while True:
                pos = bus.sync_read("Present_Position")
                print("  ".join(f"{n[:11]:>11s} {v:6.1f}" for n, v in pos.items()), end="\r", flush=True)
                time.sleep(0.1)
        except KeyboardInterrupt:
            print()
        finally:
            bus.disconnect(disable_torque=False)
        return
    problems = []
    try:
        print(f"{'joint':14s} {'id':>2s} {'ping':>5s}")
        for name, m in bus.motors.items():
            ok = bus.ping(m.id) is not None
            print(f"{name:14s} {m.id:2d} {'yes' if ok else 'NO':>5s}")
            if not ok:
                problems.append(f"{name} (id {m.id}) does not answer: check its cable")

        def read(reg):
            return bus.sync_read(reg, normalize=False)

        volts = read("Present_Voltage")
        temps = read("Present_Temperature")
        loads = read("Present_Load")
        status = read("Status")
        torque = read("Torque_Enable")
        pgain, igain, dgain = read("P_Coefficient"), read("I_Coefficient"), read("D_Coefficient")
        maxtq = read("Max_Torque_Limit")
        pos = bus.sync_read("Present_Position")  # degrees / gripper %
        limits = joint_limits(bus.calibration or robot.calibration, margin=0.0)

        print(f"\n{'joint':14s} {'volt':>5s} {'temp':>5s} {'load%':>6s} {'pos':>7s} {'limits':>17s} "
              f"{'torque':>6s} {'P/I/D':>9s} {'maxTq':>5s}  flags")
        for name in bus.motors:
            v = volts[name] / 10
            lo, hi = limits[f"{name}.pos"]
            flags = status_flags(status[name])
            print(f"{name:14s} {v:5.1f} {temps[name]:4d}C {load_percent(loads[name]):6.1f} {pos[name]:7.1f} "
                  f"[{lo:7.1f},{hi:7.1f}] {torque[name]:6d} {pgain[name]:3d}/{igain[name]}/{dgain[name]:<3d} "
                  f"{maxtq[name]:5d}  {', '.join(flags)}")
            if v < 6.0:
                problems.append(f"{name}: supply {v:.1f} V is low (expect ~7.4 V or ~12 V): check the power brick")
            if temps[name] > 50:
                problems.append(f"{name}: {temps[name]} C is hot: let it cool")
            if flags:
                problems.append(f"{name}: motor reports {', '.join(flags)}")
            if min(abs(pos[name] - lo), abs(hi - pos[name])) < 3 and name != "gripper":
                problems.append(f"{name}: resting within 3 deg of an end stop ({pos[name]:.1f})")
            if maxtq[name] < 500:
                problems.append(f"{name}: Max_Torque_Limit is only {maxtq[name]}/1000, so it may be too weak to move")

        goals, raw = read("Goal_Position"), read("Present_Position")
        for name in bus.motors:
            gap = abs(goals[name] - raw[name]) * 360 / 4095
            if gap > 5:
                problems.append(f"{name}: stored goal is {gap:.0f} deg from where it is, so plain LeRobot connect() "
                                "would make it jump (our scripts use safe_robot.connect_safely, which avoids this)")

        spread = max(volts.values()) - min(volts.values())
        if spread > 10:
            problems.append(f"voltage differs by {spread / 10:.1f} V between motors: check the daisy-chain cables")
    finally:
        bus.disconnect(disable_torque=False)

    print("\n" + ("\n".join("! " + s for s in problems) if problems else "No problems found."))


if __name__ == "__main__":
    main()
