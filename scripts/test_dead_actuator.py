from robots.spot_robot import SpotRobot
import numpy as np
import mujoco


robot = SpotRobot()

print("=" * 70)
print("DEAD ACTUATOR TEST")
print("=" * 70)

robot.reset()

# FL leg = actuators 0, 1, 2
failed_actuators = [0, 1, 2]

print("\nBefore disabling:")

for i in failed_actuators:

    print(
        f"Actuator {i}:",
        robot.model.actuator_gainprm[i],
        robot.model.actuator_biasprm[i]
    )


robot.disable_actuators(
    failed_actuators
)

print("\nAfter disabling:")

for i in failed_actuators:

    print(
        f"Actuator {i}:",
        robot.model.actuator_gainprm[i],
        robot.model.actuator_biasprm[i]
    )


print("\nTesting simulation...")

home = np.array([
    0.0, 1.04, -1.80,
    0.0, 1.04, -1.80,
    0.0, 1.04, -1.80,
    0.0, 1.04, -1.80,
], dtype=np.float32)


robot.apply_action(home)

for step in range(100):

    robot.step()

    if step % 20 == 0:

        print(
            f"step={step:3d} "
            f"qpos_FL={robot.data.qpos[7:10]} "
            f"qpos_FR={robot.data.qpos[10:13]}"
        )

print("\nTest completed.")
