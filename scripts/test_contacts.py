import numpy as np

from robots.spot_robot import SpotRobot


robot = SpotRobot()

action = np.zeros(12, dtype=np.float32)

robot.reset()

print("=" * 70)
print("MUJOCO CONTACT TEST")
print("=" * 70)

for step in range(1000):

    robot.apply_action(action)
    robot.step()

    if step % 100 == 0:

        print(
            f"Step {step:4d} | "
            f"ncon = {robot.data.ncon}"
        )

        for i in range(robot.data.ncon):

            contact = robot.data.contact[i]

            geom1 = int(contact.geom1)
            geom2 = int(contact.geom2)

            name1 = robot.model.geom(geom1).name
            name2 = robot.model.geom(geom2).name

            print(
                f"    {name1} <-> {name2}"
            )

print("=" * 70)
print("CONTACT TEST COMPLETED")
print("=" * 70)
