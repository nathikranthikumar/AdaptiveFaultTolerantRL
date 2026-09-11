"""
Evaluate policies under individual actuator failures.
"""

import os
import csv
import numpy as np
from stable_baselines3 import PPO

from environments.quadruped_env import QuadrupedEnv
from evaluation.paper_metrics import PaperMetrics


BASELINE_MODEL = "results/healthy/models/healthy_final"
FAULT_MODEL = "results/fault_tolerant/fault_tolerant_final"

NUM_EPISODES = 30

JOINT_NAMES = [
    "fl_hx",
    "fl_hy",
    "fl_kn",
    "fr_hx",
    "fr_hy",
    "fr_kn",
    "hl_hx",
    "hl_hy",
    "hl_kn",
    "hr_hx",
    "hr_hy",
    "hr_kn",
]


def evaluate(model_path, title):

    print()
    print("#" * 70)
    print(title)
    print("#" * 70)

    model = PPO.load(model_path, device="cpu")

    os.makedirs("results/evaluation", exist_ok=True)

    csv_file = open(
        "results/evaluation/single_joint_results.csv",
        "a",
        newline=""
    )

    writer = csv.writer(csv_file)

    writer.writerow([])
    writer.writerow([title])

    writer.writerow([
        "Joint",
        "Actuator",
        "Reward",
        "Distance",
        "Velocity",
        "SuccessRate",
        "FallRate",
        "contact_consistency",
        "velocity_tracking_error",
    ])

    for joint in range(12):

        env = QuadrupedEnv(randomize_faults=False)
        env.command_manager.set_fixed_command(0.5)

        rewards = []
        distances = []
        velocities = []

        successes = []
        falls = []

        contacts = []
        tracking_errors = []

        for episode in range(NUM_EPISODES):

            obs, _ = env.reset()

            env.set_fault(
                fault_type="dead",
                joint_id=joint,
                severity=1.0,
            )

            metrics = PaperMetrics()

            metrics.begin_episode(
                env.robot,
                env.command_manager,
            )

            terminated = False
            truncated = False

            while not (terminated or truncated):

                action, _ = model.predict(
                    obs,
                    deterministic=True,
                )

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

            successes.append(result["success"])
            falls.append(result["fall"])

            contacts.append(result["contact_consistency"])
            tracking_errors.append(result["velocity_tracking_error"])

        print()
        print("=" * 60)
        print(f"Joint {joint} ({JOINT_NAMES[joint]})")
        print("=" * 60)

        print(f"Reward      : {np.mean(rewards):.2f}")
        print(f"Distance    : {np.mean(distances):.3f}")
        print(f"Velocity    : {np.mean(velocities):.3f}")
        print(f"SuccessRate : {100*np.mean(successes):.1f}%")
        print(f"FallRate    : {100*np.mean(falls):.1f}%")
        print(f"Contact     : {np.mean(contacts):.2f}%")
        print(f"TrackingErr : {np.mean(tracking_errors):.4f}")

        writer.writerow([
            joint,
            JOINT_NAMES[joint],
            np.mean(rewards),
            np.mean(distances),
            np.mean(velocities),
            np.mean(successes),
            np.mean(falls),
            np.mean(contacts),
            np.mean(tracking_errors),
        ])

        env.close()

    csv_file.close()


def main():

    evaluate(
        BASELINE_MODEL,
        "Baseline PPO",
    )

    evaluate(
        FAULT_MODEL,
        "Fault-Tolerant PPO",
    )


if __name__ == "__main__":
    main()
