import csv
import os
import argparse

"""
Evaluate policies under progressively increasing fault severity.
"""

import numpy as np
from stable_baselines3 import PPO

from environments.quadruped_env import QuadrupedEnv
from evaluation.paper_metrics import PaperMetrics
from evaluation.scenarios import SEVERITY_SCENARIOS


#BASELINE_MODEL = "results/healthy/models/healthy_final"
#FAULT_MODEL = "results/fault_tolerant/fault_tolerant_final"

NUM_EPISODES = 30


def evaluate(model_path, scenario,  writer, title):
    
    model = PPO.load(model_path, device="cpu")

    all_rewards = []
    all_distances = []
    all_velocities = []
    all_falls = []
    all_success = []
    all_episode_length = []
    all_velocity_error = []
    all_contact = []

    # Healthy uses one evaluation only
    if scenario.fault_type == "healthy":
        joints = [None]
    else:
        joints = range(12)

    for joint in joints:

        env = QuadrupedEnv(randomize_faults=False)
        env.command_manager.set_fixed_command(0.5)

        if joint is not None:

            env.set_fault(
                fault_type=scenario.fault_type,
                joint_id=joint,
                severity=scenario.severity,
            )

        for _ in range(NUM_EPISODES):

            obs, _ = env.reset()

            # Re-apply the fault after every reset
            if joint is not None:

                env.set_fault(
                    fault_type=scenario.fault_type,
                    joint_id=joint,
                    severity=scenario.severity,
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

            all_rewards.append(result["reward"])
            all_distances.append(result["distance"])
            all_velocities.append(result["velocity"])
            all_falls.append(result["fall"])
            all_success.append(result["success"])

            all_episode_length.append(result["episode_length"])

            all_velocity_error.append(
                result["velocity_tracking_error"]
            )

            all_contact.append(
                result["contact_consistency"]
            )

        env.close()

    print()
    print("=" * 60)
    print(scenario.name)
    print("=" * 60)

    print(f"Reward   : {np.mean(all_rewards):.2f}")
    print(f"Distance : {np.mean(all_distances):.3f}")
    print(f"Velocity : {np.mean(all_velocities):.3f}")
    print(f"FallRate : {100*np.mean(all_falls):.1f}%")

    reward = np.mean(all_rewards)
    distance = np.mean(all_distances)
    velocity = np.mean(all_velocities)
    fall_rate = 100 * np.mean(all_falls)
    success_rate = 100 * np.mean(all_success)

    episode_length = np.mean(all_episode_length)

    velocity_error = np.mean(all_velocity_error)

    contact_consistency = np.mean(all_contact)

    writer.writerow([
        title,
        scenario.name,
        reward,
        distance,
        velocity,
        fall_rate,
        success_rate,
        episode_length,
        velocity_error,
        contact_consistency,
    ])

def evaluate_model(model_path, title, csv_mode, output_dir):

    print()
    print("#" * 70)
    print(title)
    print("#" * 70)
    
    os.makedirs(output_dir, exist_ok=True)

    csv_file = open(
        os.path.join(output_dir, "severity.csv"),
        csv_mode,
        newline=""
    )
    writer = csv.writer(csv_file)
    
    if csv_mode == "w":
        writer.writerow([
            "Method",
            "Scenario",
            "Reward",
            "Distance",
            "Velocity",
            "FallRate",
            "SuccessRate",
            "EpisodeLength",
            "VelocityTrackingError",
            "ContactConsistency",
        ])
    
    
    for scenario in SEVERITY_SCENARIOS:
        evaluate(model_path, scenario, writer, title)
        
    csv_file.close()

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--baseline",
        required=True,
        help="Healthy PPO model"
    )

    parser.add_argument(
        "--fault",
        required=True,
        help="Fault tolerant PPO model"
    )

    parser.add_argument(
        "--output",
        default="results"
    )

    args = parser.parse_args()

    print("\n")
    print("#"*70)
    print("Baseline PPO")
    print("#"*70)

    evaluate_model(args.baseline, "Baseline PPO",  "w", args.output,)

    print("\n")
    print("#"*70)
    print("Fault-Tolerant PPO")
    print("#"*70)

    evaluate_model(args.fault, "Fault-Tolerant PPO",  "a", args.output,)


if __name__ == "__main__":
    main()
#def main():

   # evaluate_model(BASELINE_MODEL, "Baseline PPO")

   # evaluate_model(FAULT_MODEL, "Fault-Tolerant PPO")


#if __name__ == "__main__":
 #   main()
