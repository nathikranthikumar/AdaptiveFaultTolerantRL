"""
Rigorous evaluation of Healthy PPO and Fault-Tolerant PPO
under complete single-leg failure.

Conditions:
    Healthy
    FL dead
    FR dead
    HL dead
    HR dead

All evaluations use:
    Commanded forward velocity = 0.5 m/s
    10 episodes per condition
    Maximum episode length = 1000 steps

Policies:
    1. Healthy PPO
    2. Fault-Tolerant PPO
"""

import os
import csv
import numpy as np

from stable_baselines3 import PPO

from environments.quadruped_env import QuadrupedEnv
from evaluation.locomotion_metrics import LocomotionMetrics


# ============================================================
# Configuration
# ============================================================

NUM_EPISODES = 10
MAX_STEPS = 1000
COMMAND_VELOCITY = 0.5

RESULT_DIR = "results/final_leg_failure"
os.makedirs(RESULT_DIR, exist_ok=True)


# ============================================================
# Model paths
# ============================================================

MODELS = {
    "healthy_policy":
        "results/healthy/seed_0/models/healthy_seed_0.zip",

    "fault_tolerant_policy":
        "results/fault_tolerant/seed_0/models/fault_tolerant_seed_0.zip",
}


# ============================================================
# Verified actuator mapping
# ============================================================

LEG_JOINTS = {

    "healthy": [],

    "FL": [0, 1, 2],

    "FR": [3, 4, 5],

    "HL": [6, 7, 8],

    "HR": [9, 10, 11],
}


# ============================================================
# Conditions
# ============================================================

CONDITIONS = [
    "healthy",
    "FL",
    "FR",
    "HL",
    "HR",
]


# ============================================================
# Load models
# ============================================================

print("=" * 80)
print("LOADING PPO POLICIES")
print("=" * 80)

models = {}

for policy_name, model_path in MODELS.items():

    print()
    print(f"Policy: {policy_name}")
    print(f"Model : {model_path}")

    models[policy_name] = PPO.load(
        model_path,
        device="cpu",
    )

    print("Loaded successfully.")


# ============================================================
# Evaluate one policy / one condition
# ============================================================

def evaluate_condition(model, policy_name, condition):

    print()
    print("=" * 80)
    print(f"POLICY    : {policy_name}")
    print(f"CONDITION : {condition}")
    print("=" * 80)

    episode_results = []

    for episode in range(NUM_EPISODES):

        # ----------------------------------------------------
        # Create fresh environment
        # ----------------------------------------------------

        env = QuadrupedEnv(
            randomize_faults=False
        )

        # ----------------------------------------------------
        # Reset first
        # ----------------------------------------------------

        obs, info = env.reset()

        # ----------------------------------------------------
        # IMPORTANT:
        # Set fixed command AFTER reset.
        # ----------------------------------------------------

        env.command_manager.set_fixed_command(
            COMMAND_VELOCITY
        )

        # ----------------------------------------------------
        # Apply complete leg failure AFTER reset
        # ----------------------------------------------------

        if condition != "healthy":

            env.fault_injector.set_leg_fault(
                fault_type="leg_dead",
                leg_joints=LEG_JOINTS[condition],
                severity=1.0,
            )

        # ----------------------------------------------------
        # Metrics
        # ----------------------------------------------------

        metrics = LocomotionMetrics()

        total_reward = 0.0
        steps = 0

        # ----------------------------------------------------
        # Rollout
        # ----------------------------------------------------

        for step in range(MAX_STEPS):

            action, _ = model.predict(
                obs,
                deterministic=True,
            )

            obs, reward, terminated, truncated, info = env.step(
                action
            )

            metrics.update(
                reward,
                env.unwrapped.robot
            )

            total_reward += float(reward)

            steps += 1

            if terminated or truncated:
                break

        # ----------------------------------------------------
        # Metrics
        # ----------------------------------------------------

        result = metrics.compute()

        result["policy"] = policy_name
        result["condition"] = condition
        result["episode"] = episode + 1
        result["steps"] = steps

        result["survived"] = (
            steps >= MAX_STEPS
        )

        result["fell"] = (
            steps < MAX_STEPS
        )

        result["command_velocity"] = COMMAND_VELOCITY

        episode_results.append(result)

        print(
            f"Episode {episode + 1:02d} | "
            f"Reward = {result['total_reward']:.3f} | "
            f"Steps = {steps} | "
            f"Distance = {result['distance']:.3f} m | "
            f"Velocity = "
            f"{result['average_forward_velocity']:.3f} m/s | "
            f"Height = "
            f"{result['mean_base_height']:.3f} m"
        )

        env.close()

    return episode_results


# ============================================================
# Run all experiments
# ============================================================

all_results = []

for policy_name, model in models.items():

    for condition in CONDITIONS:

        results = evaluate_condition(
            model,
            policy_name,
            condition,
        )

        all_results.extend(results)


# ============================================================
# Save episode-level CSV
# ============================================================

episode_csv = os.path.join(
    RESULT_DIR,
    "episode_metrics.csv"
)

fieldnames = [
    "policy",
    "condition",
    "episode",
    "command_velocity",
    "steps",
    "total_reward",
    "distance",
    "net_x_displacement",
    "average_forward_velocity",
    "forward_velocity_std",
    "mean_base_height",
    "base_height_std",
    "minimum_base_height",
    "maximum_base_height",
    "episode_length",
    "survived",
    "fell",
]


with open(
    episode_csv,
    "w",
    newline=""
) as f:

    writer = csv.DictWriter(
        f,
        fieldnames=fieldnames
    )

    writer.writeheader()

    for result in all_results:

        writer.writerow({
            key: result.get(key, "")
            for key in fieldnames
        })


print()
print("=" * 80)
print("EPISODE RESULTS SAVED")
print("=" * 80)

print(episode_csv)


# ============================================================
# Generate summary
# ============================================================

summary_csv = os.path.join(
    RESULT_DIR,
    "summary.csv"
)

summary_rows = []


for policy_name in MODELS.keys():

    for condition in CONDITIONS:

        subset = [
            r for r in all_results
            if r["policy"] == policy_name
            and r["condition"] == condition
        ]

        rewards = np.array([
            r["total_reward"]
            for r in subset
        ])

        distances = np.array([
            r["distance"]
            for r in subset
        ])

        velocities = np.array([
            r["average_forward_velocity"]
            for r in subset
        ])

        heights = np.array([
            r["mean_base_height"]
            for r in subset
        ])

        height_std = np.array([
            r["base_height_std"]
            for r in subset
        ])

        survival = np.array([
            r["survived"]
            for r in subset
        ], dtype=float)

        summary_rows.append({

            "policy":
                policy_name,

            "condition":
                condition,

            "reward_mean":
                np.mean(rewards),

            "reward_std":
                np.std(rewards),

            "distance_mean":
                np.mean(distances),

            "distance_std":
                np.std(distances),

            "velocity_mean":
                np.mean(velocities),

            "velocity_std":
                np.std(velocities),

            "height_mean":
                np.mean(heights),

            "height_std":
                np.mean(height_std),

            "survival_percent":
                100.0 * np.mean(survival),

        })


# ============================================================
# Save summary CSV
# ============================================================

summary_fields = [
    "policy",
    "condition",
    "reward_mean",
    "reward_std",
    "distance_mean",
    "distance_std",
    "velocity_mean",
    "velocity_std",
    "height_mean",
    "height_std",
    "survival_percent",
]


with open(
    summary_csv,
    "w",
    newline=""
) as f:

    writer = csv.DictWriter(
        f,
        fieldnames=summary_fields
    )

    writer.writeheader()

    for row in summary_rows:

        writer.writerow(row)


# ============================================================
# Print final summary
# ============================================================

print()
print("=" * 100)
print("FINAL LEG-FAILURE SUMMARY")
print("=" * 100)

print(
    f"{'Policy':<25}"
    f"{'Condition':<10}"
    f"{'Reward':>18}"
    f"{'Distance':>18}"
    f"{'Velocity':>18}"
    f"{'Survival':>12}"
)

print("-" * 100)


for row in summary_rows:

    reward_text = (
        f"{row['reward_mean']:.2f} "
        f"+/- {row['reward_std']:.2f}"
    )

    distance_text = (
        f"{row['distance_mean']:.3f} "
        f"+/- {row['distance_std']:.3f}"
    )

    velocity_text = (
        f"{row['velocity_mean']:.3f} "
        f"+/- {row['velocity_std']:.3f}"
    )

    survival_text = (
        f"{row['survival_percent']:.1f}%"
    )

    print(
        f"{row['policy']:<25}"
        f"{row['condition']:<10}"
        f"{reward_text:>18}"
        f"{distance_text:>18}"
        f"{velocity_text:>18}"
        f"{survival_text:>12}"
    )


print("=" * 100)

print()
print("Episode CSV :")
print(episode_csv)

print()
print("Summary CSV :")
print(summary_csv)
