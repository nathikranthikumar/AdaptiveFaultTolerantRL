import os
import numpy as np

from stable_baselines3 import PPO

from environments.quadruped_env import QuadrupedEnv
from evaluation.locomotion_metrics import LocomotionMetrics


MODEL_PATH = "results/healthy/seed_0/models/healthy_seed_0.zip"

NUM_EPISODES = 10
MAX_STEPS = 1000

LEGS = {
    "FL": [0, 1, 2],
    "FR": [3, 4, 5],
    "HL": [6, 7, 8],
    "HR": [9, 10, 11],
}


def evaluate_leg_failure(leg_name, joints):

    print("\n" + "=" * 70)
    print(f"HEALTHY POLICY UNDER {leg_name} COMPLETE LEG FAILURE")
    print("=" * 70)

    env = QuadrupedEnv(randomize_faults=False)

    model = PPO.load(
        MODEL_PATH,
        env=env,
        device="cpu",
    )

    rewards = []
    lengths = []
    distances = []
    velocities = []
    heights = []

    for episode in range(NUM_EPISODES):

        obs, info = env.reset()

        # Disable one complete leg AFTER reset.
        env.set_leg_fault(
            fault_type="leg_dead",
            leg_joints=joints,
            severity=1.0,
        )

        metrics = LocomotionMetrics()

        total_reward = 0.0
        steps = 0

        initial_x = float(env.robot.data.qpos[0])

        for step in range(MAX_STEPS):

            action, _ = model.predict(
                obs,
                deterministic=True,
            )

            obs, reward, terminated, truncated, info = env.step(action)

            metrics.update(
                reward,
                env.robot,
            )

            total_reward += float(reward)
            steps += 1

            if terminated or truncated:
                break

        final_x = float(env.robot.data.qpos[0])

        episode_metrics = metrics.compute()

        distance = final_x - initial_x

        rewards.append(total_reward)
        lengths.append(steps)
        distances.append(distance)

        velocities.append(
            episode_metrics["average_forward_velocity"]
        )

        heights.append(
            episode_metrics["mean_base_height"]
        )

        print(
            f"Episode {episode + 1:02d} | "
            f"Reward = {total_reward:.3f} | "
            f"Steps = {steps} | "
            f"Distance = {distance:.3f} m | "
            f"Velocity = "
            f"{episode_metrics['average_forward_velocity']:.3f} m/s"
        )

    print("\n" + "-" * 70)
    print(f"{leg_name} FAILURE SUMMARY")
    print("-" * 70)

    print(
        f"Mean Reward : "
        f"{np.mean(rewards):.3f} ± "
        f"{np.std(rewards):.3f}"
    )

    print(
        f"Mean Length : "
        f"{np.mean(lengths):.2f} ± "
        f"{np.std(lengths):.2f}"
    )

    print(
        f"Mean Distance : "
        f"{np.mean(distances):.3f} ± "
        f"{np.std(distances):.3f} m"
    )

    print(
        f"Mean Velocity : "
        f"{np.mean(velocities):.3f} ± "
        f"{np.std(velocities):.3f} m/s"
    )

    print(
        f"Mean Height : "
        f"{np.mean(heights):.3f} ± "
        f"{np.std(heights):.3f} m"
    )

    env.close()


if __name__ == "__main__":

    for leg_name, joints in LEGS.items():

        evaluate_leg_failure(
            leg_name,
            joints,
        )
