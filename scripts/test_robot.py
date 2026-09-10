#import sys
#from pathlib import Path

#project_root = Path(__file__).resolve().parents[1]
#sys.path.append(str(project_root))

#from robots.spot_robot import SpotRobot

#robot = SpotRobot()

#print("Robot Loaded Successfully")
#print(f"Number of joints      : {robot.model.njnt}")
#print(f"Number of actuators   : {robot.model.nu}")
#print(f"qpos dimension        : {len(robot.data.qpos)}")
#print(f"qvel dimension        : {len(robot.data.qvel)}")

import mujoco
from robots.spot_robot import SpotRobot

robot = SpotRobot()
robot.reset()

# Home actuator values from spot.xml
robot.data.ctrl[:] = [0, 1.04, -1.8,
                      0, 1.04, -1.8,
                      0, 1.04, -1.8,
                      0, 1.04, -1.8]

for i in range(2000):
    mujoco.mj_step(robot.model, robot.data)

    if i % 100 == 0:
        print(
            i,
            robot.data.qpos[0],
            robot.data.qpos[2]
        )
