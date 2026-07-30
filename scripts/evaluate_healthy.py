import numpy as np

from stable_baselines3 import PPO

from environments.quadruped_env import QuadrupedEnv
from evaluation.locomotion_metrics import LocomotionMetrics

MODEL_PATH = "results/healthy/models/healthy_final.zip"

NUM_EPISODES = 10
MAX_STEPS = 1000


env = QuadrupedEnv()

model = PPO.load(
    MODEL_PATH,
    env=env,
    device="cpu",
)


episode_rewards = []
episode_lengths = []


print("=" * 70)
print("HEALTHY POLICY EVALUATION")
print("=" * 70)


for episode in range(NUM_EPISODES):

    obs, info = env.reset()
    metrics = LocomotionMetrics()

    total_reward = 0.0
    steps = 0

    for step in range(MAX_STEPS):

        action, _ = model.predict(
            obs,
            deterministic=True,
        )

        obs, reward, terminated, truncated, info = env.step(action)
        metrics.update(
            reward,
            env.unwrapped.robot
        )

        total_reward += float(reward)

        steps += 1

        if terminated or truncated:
            break

    episode_rewards.append(total_reward)
    episode_lengths.append(steps)
    episode_metrics = metrics.compute()
    

    print(
        f"Episode {episode + 1:02d} | "
        f"Reward = {total_reward:.3f} | "
        f"Steps = {steps}"
    )
    print(
        f"Distance = "
        f"{episode_metrics['distance']:.3f} m | "
        f"Velocity = "
        f"{episode_metrics['average_forward_velocity']:.3f} m/s | "
        f"Height = "
        f"{episode_metrics['mean_base_height']:.3f} m"
    )

print("=" * 70)
print("SUMMARY")
print("=" * 70)

print(
    f"Mean Reward : "
    f"{np.mean(episode_rewards):.3f} ± "
    f"{np.std(episode_rewards):.3f}"
)

print(
    f"Mean Length : "
    f"{np.mean(episode_lengths):.2f} ± "
    f"{np.std(episode_lengths):.2f}"
)
