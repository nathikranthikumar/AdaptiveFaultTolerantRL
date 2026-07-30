import numpy as np

from environments.quadruped_env import QuadrupedEnv


print("=" * 60)
print("FAULT ENVIRONMENT INTEGRATION TEST")
print("=" * 60)

env = QuadrupedEnv()

observation, info = env.reset()

print("Initial observation shape:", observation.shape)

action = np.ones(12, dtype=np.float32)

for step in range(10):

    observation, reward, terminated, truncated, info = env.step(action)

    print(
        f"Step {step + 1:02d} | "
        f"Reward = {reward:.4f} | "
        f"Terminated = {terminated} | "
        f"Truncated = {truncated}"
    )

    if terminated or truncated:
        break

env.close()

print("=" * 60)
print("FAULT ENVIRONMENT TEST COMPLETED")
print("=" * 60)
