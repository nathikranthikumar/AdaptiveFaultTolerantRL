import numpy as np

from stable_baselines3 import PPO

from environments.quadruped_env import QuadrupedEnv
from evaluation.locomotion_metrics import LocomotionMetrics


# ============================================================
# Configuration
# ============================================================

MODEL_PATH = "results/healthy/seed_0/models/healthy_seed_0.zip"

NUM_EPISODES = 10
MAX_STEPS = 1000


# ============================================================
# Environment
# ============================================================

env = QuadrupedEnv(randomize_faults=False)

env.command_manager.set_fixed_command(0.5)

model = PPO.load(
    MODEL_PATH,
    env=env,
    device="cpu",
)


# ============================================================
# Storage
# ============================================================

episode_rewards = []
episode_lengths = []

episode_distances = []
episode_velocities = []
episode_heights = []


# ============================================================
# Evaluation
# ============================================================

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

        # IMPORTANT:
        # env is a direct QuadrupedEnv instance.
        metrics.update(
            reward,
            env.robot,
        )

        total_reward += float(reward)

        steps += 1

        if terminated or truncated:
            break

    # --------------------------------------------------------
    # Compute episode metrics
    # --------------------------------------------------------

    episode_metrics = metrics.compute()

    episode_rewards.append(
        episode_metrics["total_reward"]
    )

    episode_lengths.append(
        episode_metrics["episode_length"]
    )

    episode_distances.append(
        episode_metrics["distance"]
    )

    episode_velocities.append(
        episode_metrics["average_forward_velocity"]
    )

    episode_heights.append(
        episode_metrics["mean_base_height"]
    )

    # --------------------------------------------------------
    # Episode output
    # --------------------------------------------------------

    print(
        f"Episode {episode + 1:02d} | "
        f"Reward = {episode_metrics['total_reward']:.3f} | "
        f"Steps = {episode_metrics['episode_length']} | "
        f"Distance = {episode_metrics['distance']:.3f} m | "
        f"Velocity = "
        f"{episode_metrics['average_forward_velocity']:.3f} m/s | "
        f"Height = "
        f"{episode_metrics['mean_base_height']:.3f} m"
    )


# ============================================================
# Summary
# ============================================================

print()
print("=" * 70)
print("HEALTHY POLICY SUMMARY")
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

print(
    f"Mean Distance : "
    f"{np.mean(episode_distances):.3f} ± "
    f"{np.std(episode_distances):.3f} m"
)

print(
    f"Mean Velocity : "
    f"{np.mean(episode_velocities):.3f} ± "
    f"{np.std(episode_velocities):.3f} m/s"
)

print(
    f"Mean Height : "
    f"{np.mean(episode_heights):.3f} ± "
    f"{np.std(episode_heights):.3f} m"
)

print("=" * 70)
