import numpy as np
import mujoco

from environments.quadruped_env import QuadrupedEnv


env = QuadrupedEnv(randomize_faults=False)
env.reset()

model = env.robot.model
data = env.robot.data

home = np.array([
    0.0, 1.04, -1.80,
    0.0, 1.04, -1.80,
    0.0, 1.04, -1.80,
    0.0, 1.04, -1.80,
], dtype=np.float64)

data.ctrl[:] = home

print("=" * 70)
print("BASELINE: ALL ACTUATORS ACTIVE")
print("=" * 70)

print("\nInitial joint positions:")
print(data.qpos[7:19])

print("\nInitial joint velocities:")
print(data.qvel[6:18])

for _ in range(100):
    mujoco.mj_step(model, data)

print("\nAfter 100 MuJoCo steps")

print("\nJoint positions:")
print(data.qpos[7:19])

print("\nJoint velocities:")
print(data.qvel[6:18])

print("\nControl:")
print(data.ctrl)

env.close()
