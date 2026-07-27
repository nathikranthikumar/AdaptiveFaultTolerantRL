import numpy as np

from environments.quadruped_env import QuadrupedEnv

env = QuadrupedEnv()

obs, info = env.reset()

print("Testing reward function...\n")

for i in range(10):

    action = np.zeros(12, dtype=np.float32)

    obs, reward, terminated, truncated, info = env.step(action)

    print(f"Step {i+1:2d} | Reward = {reward:.4f}")
