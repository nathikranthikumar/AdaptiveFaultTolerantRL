import sys
from pathlib import Path

project_root = Path(__file__).resolve().parents[1]
sys.path.append(str(project_root))

from robots.spot_robot import SpotRobot

robot = SpotRobot()

print("Robot Loaded Successfully")
print(f"Number of joints      : {robot.model.njnt}")
print(f"Number of actuators   : {robot.model.nu}")
print(f"qpos dimension        : {len(robot.data.qpos)}")
print(f"qvel dimension        : {len(robot.data.qvel)}")
