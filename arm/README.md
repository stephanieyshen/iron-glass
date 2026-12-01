# arm/: SO-101 follower arm

Separate from the vision code in `src/`. Uses Hugging Face LeRobot (installed into `arm/.venv`, Python 3.12).

## One-time setup

```bash
cd ~/code/iron-glass/arm
/opt/homebrew/bin/python3.12 -m venv .venv
source .venv/bin/activate
pip install 'lerobot[feetech]'
```

1. **Find the port.** Power the arm, plug in USB, run `lerobot-find-port`, unplug USB when asked, press Enter. It prints something like `/dev/tty.usbmodem585A0076841`.
2. **Motor IDs** (only if the motors were never set up): `lerobot-setup-motors --robot.type=so101_follower --robot.port=<PORT>`. It asks you to connect one motor at a time to the board, gripper first.
3. **Calibrate:**
   ```bash
   lerobot-calibrate --robot.type=so101_follower --robot.port=<PORT> --robot.id=iron_glass_follower
   ```
   Move every joint to the middle of its range, press Enter, then move each joint slowly through its full range, then press Enter. Calibration is saved under `~/.cache/huggingface/lerobot/calibration/`.

## Test move

```bash
source .venv/bin/activate
python move_test.py --port <PORT>
```

Nudges shoulder pan, elbow, wrist flex, wrist roll and gripper by about 10 degrees each, slowly (10 deg/s), and returns. Shoulder lift is left alone. Ctrl+C glides back to the start pose, then turns torque off. Torque off means the arm goes limp, so start with it resting in a supported pose.

## Diagnostics and tests

- `python diagnose.py --port <PORT>`: read-only health check (voltage, temperature, load, error flags, position vs limits). Nothing moves.
- `python joint_test.py --port <PORT> [--joints elbow_flex wrist_flex] [--amplitude 15] [--p 10]`: moves one joint at a time, toward the middle of its range first, and reports OK / STUCK / MISSED / SHAKY with peak load. CSV log goes to `../out/arm/`.
- `pytest tests` (from `arm/`, using `arm/.venv`): unit tests for the motion math in `motion.py`.
