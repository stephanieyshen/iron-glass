"""Connect to the SO-101 follower without the arm jumping.

LeRobot's SO101Follower.connect() turns torque on without first setting each motor's goal to its
current position. Feetech motors drive to whatever Goal_Position they last stored (from an old run,
or from before the arm was moved by hand), so the arm can leap the moment it connects.

connect_safely() writes Goal_Position = Present_Position with torque off first, then connects.
"""

from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig

ROBOT_ID = "iron_glass_follower"


def sync_goals_to_present(bus) -> dict:
    """With torque off, set every motor's stored goal to where it is now. Returns the raw positions."""
    bus.disable_torque()
    present = bus.sync_read("Present_Position", normalize=False)
    bus.sync_write("Goal_Position", present, normalize=False)
    return present


def connect_safely(port: str, **config_kwargs) -> SO101Follower:
    config = SO101FollowerConfig(port=port, id=ROBOT_ID, **config_kwargs)
    robot = SO101Follower(config)
    robot.bus.connect()
    sync_goals_to_present(robot.bus)
    robot.bus.disconnect(disable_torque=False)
    robot.connect(calibrate=False)  # configure() re-enables torque; goals now equal positions
    if not robot.is_calibrated:
        robot.disconnect()
        raise SystemExit("Arm not calibrated: see arm/README.md")
    return robot
