"""
Evaluate policies under multiple simultaneous actuator failures.
"""

import numpy as np
from stable_baselines3 import PPO

from environments.quadruped_env import QuadrupedEnv
from evaluation.paper_metrics import PaperMetrics
from evaluation.scenarios import MULTI_FAULTS

BASELINE_MODEL = "results/healthy/models/healthy_final"
FAULT_MODEL = "results/fault_tolerant/fault_tolerant_final"

NUM_EPISODES = 30


def evaluate(model_path, scenario):

    env = QuadrupedEnv(randomize_faults=False)
    env.command_manager.set_fixed_command(0.5)

    model = PPO.load(model_path, device="cpu")

    rewards = []
    distances = []
    velocities = []
    falls = []

    for episode in range(NUM_EPISODES):

        obs, _ = env.reset()

        env.set_multi_fault(
            fault_type=scenario["fault_type"],
            joint_ids=scenario["joint_ids"],
            severity=scenario["severity"],
        )

        metrics = PaperMetrics()
        metrics.begin_episode(env.robot, env.command_manager)

        terminated = False
        truncated = False

        while not (terminated or truncated):

            action, _ = model.predict(obs, deterministic=True)

            obs, reward, terminated, truncated, _ = env.step(action)

            metrics.update(
                env.robot,
                reward,
                terminated,
                env.command_manager,
            )

        result = metrics.results()

        rewards.append(result["reward"])
        distances.append(result["distance"])
        velocities.append(result["velocity"])
        falls.append(result["fall"])

    print()
    print("=" * 60)
    print(scenario["name"])
    print("=" * 60)

    print(f"Reward   : {np.mean(rewards):.2f}")
    print(f"Distance : {np.mean(distances):.3f}")
    print(f"Velocity : {np.mean(velocities):.3f}")
    print(f"FallRate : {100*np.mean(falls):.1f}%")

    env.close()


def evaluate_model(model_path, title):

    print()
    print("#" * 70)
    print(title)
    print("#" * 70)

    for scenario in MULTI_FAULTS:
        evaluate(model_path, scenario)


def main():

    evaluate_model(BASELINE_MODEL, "Baseline PPO")

    evaluate_model(FAULT_MODEL, "Fault-Tolerant PPO")


if __name__ == "__main__":
    main()
