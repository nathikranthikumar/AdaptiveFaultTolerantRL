import mujoco
from robots.spot_robot import SpotRobot

robot = SpotRobot()

print("\nActuator Mapping")
print("=" * 60)

for i in range(robot.model.nu):

    actuator_name = mujoco.mj_id2name(
        robot.model,
        mujoco.mjtObj.mjOBJ_ACTUATOR,
        i,
    )

    trnid = robot.model.actuator_trnid[i, 0]

    joint_name = mujoco.mj_id2name(
        robot.model,
        mujoco.mjtObj.mjOBJ_JOINT,
        trnid,
    )

    print(f"{i:2d} : {actuator_name:25s} --> {joint_name}")
