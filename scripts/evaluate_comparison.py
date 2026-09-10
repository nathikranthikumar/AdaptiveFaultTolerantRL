import csv
from pathlib import Path

import numpy as np
from stable_baselines3 import PPO

from environments.quadruped_env import QuadrupedEnv
from evaluation.paper_metrics import PaperMetrics


# ============================================================
# Configuration
# ============================================================

NUM_EPISODES = 30

MODELS = {
    "Baseline_PPO": "results/healthy/models/healthy_final",
    "Fault_Tolerant_PPO": "results/fault_tolerant/fault_tolerant_final",
}

OUTPUT_DIR = Path("results/comparison")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# Fixed evaluation seeds
SEEDS = list(range(NUM_EPISODES))


# ============================================================
# Scenarios
# ============================================================

SCENARIOS = [
    ("Healthy", {}),
    (
        "Weak Joint",
        dict(
            fault_type="weak",
            joint_id=0,
            severity=0.2,
        ),
    ),
    (
        "Dead Joint",
        dict(
            fault_type="dead",
            joint_id=0,
        ),
    ),
    (
        "Noisy Joint",
        dict(
            fault_type="noisy",
            joint_id=0,
        ),
    ),
    (
        "Stuck Joint",
        dict(
            fault_type="stuck",
            joint_id=0,
        ),
    ),
    (
        "Front Left",
        dict(
            fault_type="dead",
            leg_joints=[0, 1, 2],
        ),
    ),
    (
        "Front Right",
        dict(
            fault_type="dead",
            leg_joints=[3, 4, 5],
        ),
    ),
    (
        "Rear Left",
        dict(
            fault_type="dead",
            leg_joints=[6, 7, 8],
        ),
    ),
    (
        "Rear Right",
        dict(
            fault_type="dead",
            leg_joints=[9, 10, 11],
        ),
    ),
]


# ============================================================
# Evaluation function
# ============================================================

def evaluate_model(model_name, model_path):

    print("\n" + "=" * 70)
    print(f"MODEL: {model_name}")
    print(f"PATH : {model_path}")
    print("=" * 70)

    env = QuadrupedEnv(randomize_faults=False)

    model = PPO.load(
        model_path,
        device="cpu",
    )

    all_results = []

    for scenario_name, fault_kwargs in SCENARIOS:

        print("\n" + "-" * 70)
        print(f"{model_name} | {scenario_name}")
        print("-" * 70)

        env.set_fault(**fault_kwargs)

        scenario_results = []

        for episode, seed in enumerate(SEEDS):

            # Reset using the same seed for both policies
            obs, info = env.reset(seed=seed)

            metrics = PaperMetrics()

            # Pass command manager if available
            command_manager = getattr(
                env,
                "command_manager",
                None,
            )

            metrics.begin_episode(
                env.robot,
                command_manager=command_manager,
            )

            done = False

            while not done:

                action, _ = model.predict(
                    obs,
                    deterministic=True,
                )

                obs, reward, terminated, truncated, info = env.step(
                    action
                )

                metrics.update(
                    env.robot,
                    reward,
                    terminated,
                    command_manager=command_manager,
                )

                done = terminated or truncated

            result = metrics.results()

            scenario_results.append(result)

        # ----------------------------------------------------
        # Aggregate
        # ----------------------------------------------------

        rewards = np.array(
            [r["reward"] for r in scenario_results]
        )

        lengths = np.array(
            [r["steps"] for r in scenario_results]
        )

        distances = np.array(
            [r["distance"] for r in scenario_results]
        )

        velocities = np.array(
            [r["velocity"] for r in scenario_results]
        )

        falls = np.array(
            [r["fall"] for r in scenario_results]
        )

        successes = np.array(
            [r["success"] for r in scenario_results]
        )

        velocity_errors = np.array(
            [
                r["velocity_tracking_error"]
                for r in scenario_results
            ]
        )

        contact_consistency = np.array(
            [
                r["contact_consistency"]
                for r in scenario_results
            ]
        )

        result = {
            "Model": model_name,
            "Scenario": scenario_name,

            "Reward_Mean": np.mean(rewards),
            "Reward_STD": np.std(rewards),

            "EpisodeLength_Mean": np.mean(lengths),
            "EpisodeLength_STD": np.std(lengths),

            "Distance_Mean_m": np.mean(distances),
            "Distance_STD_m": np.std(distances),

            "Velocity_Mean_mps": np.mean(velocities),
            "Velocity_STD_mps": np.std(velocities),

            "FallRate_percent": 100.0 * np.mean(falls),

            "SurvivalRate_percent": 100.0 * np.mean(successes),

            "VelocityTrackingError_Mean_mps":
                np.mean(velocity_errors),

            "VelocityTrackingError_STD_mps":
                np.std(velocity_errors),

            "ContactConsistency_Mean_percent":
                np.mean(contact_consistency),

            "ContactConsistency_STD_percent":
                np.std(contact_consistency),
        }

        all_results.append(result)

        print(
            f"Reward      : "
            f"{result['Reward_Mean']:.2f} ± "
            f"{result['Reward_STD']:.2f}"
        )

        print(
            f"Length      : "
            f"{result['EpisodeLength_Mean']:.1f} ± "
            f"{result['EpisodeLength_STD']:.1f}"
        )

        print(
            f"Distance    : "
            f"{result['Distance_Mean_m']:.3f} ± "
            f"{result['Distance_STD_m']:.3f} m"
        )

        print(
            f"Velocity    : "
            f"{result['Velocity_Mean_mps']:.3f} ± "
            f"{result['Velocity_STD_mps']:.3f} m/s"
        )

        print(
            f"Fall Rate   : "
            f"{result['FallRate_percent']:.1f}%"
        )

        print(
            f"Survival    : "
            f"{result['SurvivalRate_percent']:.1f}%"
        )

        print(
            f"Velocity Err: "
            f"{result['VelocityTrackingError_Mean_mps']:.4f} ± "
            f"{result['VelocityTrackingError_STD_mps']:.4f} m/s"
        )

        print(
            f"Contact Cons: "
            f"{result['ContactConsistency_Mean_percent']:.2f}%"
        )

    return all_results


# ============================================================
# Run both models
# ============================================================

combined_results = []

for model_name, model_path in MODELS.items():

    results = evaluate_model(
        model_name,
        model_path,
    )

    combined_results.extend(results)


# ============================================================
# Save raw comparison data
# ============================================================

raw_file = OUTPUT_DIR / "raw_comparison.csv"

fieldnames = list(
    combined_results[0].keys()
)

with open(
    raw_file,
    "w",
    newline="",
) as f:

    writer = csv.DictWriter(
        f,
        fieldnames=fieldnames,
    )

    writer.writeheader()
    writer.writerows(combined_results)


print("\n" + "=" * 70)
print("COMPARISON EVALUATION COMPLETED")
print("=" * 70)

print(f"\nSaved:")
print(raw_file)
