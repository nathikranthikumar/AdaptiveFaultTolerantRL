import csv
import numpy as np

from stable_baselines3 import PPO

from environments.quadruped_env import QuadrupedEnv
from evaluation.paper_metrics import PaperMetrics


# =============================================================
# CONFIGURATION
# =============================================================

MODEL_PATH = "results/fault_tolerant/fault_tolerant_final"

NUM_EPISODES = 30

OUTPUT_DIR = "results/fault_tolerant"


# =============================================================
# FAULT SCENARIOS
# =============================================================

SCENARIOS = [
    (
        "Healthy",
        {}
    ),

    (
        "Weak Joint",
        dict(
            fault_type="weak",
            joint_id=0,
            severity=0.2,
        )
    ),

    (
        "Dead Joint",
        dict(
            fault_type="dead",
            joint_id=0,
        )
    ),

    (
        "Noisy Joint",
        dict(
            fault_type="noisy",
            joint_id=0,
        )
    ),

    (
        "Stuck Joint",
        dict(
            fault_type="stuck",
            joint_id=0,
        )
    ),

    (
        "Front Left",
        dict(
            fault_type="dead",
            leg_joints=[0, 1, 2],
        )
    ),

    (
        "Front Right",
        dict(
            fault_type="dead",
            leg_joints=[3, 4, 5],
        )
    ),

    (
        "Rear Left",
        dict(
            fault_type="dead",
            leg_joints=[6, 7, 8],
        )
    ),

    (
        "Rear Right",
        dict(
            fault_type="dead",
            leg_joints=[9, 10, 11],
        )
    ),
]


# =============================================================
# ENVIRONMENT
# =============================================================

env = QuadrupedEnv()


# =============================================================
# LOAD TRAINED POLICY
# =============================================================

model = PPO.load(
    MODEL_PATH,
    device="cpu",
)


# =============================================================
# STORAGE
# =============================================================

all_episode_results = []
summary = []


# =============================================================
# HEADER
# =============================================================

print("=" * 70)
print("PAPER EVALUATION")
print("=" * 70)

print(f"\nModel      : {MODEL_PATH}")
print(f"Episodes   : {NUM_EPISODES}")
print()


# =============================================================
# FIRST PASS
# Evaluate every scenario
# =============================================================

scenario_results = {}


for scenario_name, kwargs in SCENARIOS:

    print("\n" + "=" * 70)
    print(scenario_name)
    print("=" * 70)

    env.set_fault(**kwargs)

    rewards = []
    lengths = []
    distances = []
    velocities = []
    falls = []
    successes = []
    velocity_errors = []
    contact_consistencies = []

    # ---------------------------------------------------------
    # Episodes
    # ---------------------------------------------------------

    for episode in range(NUM_EPISODES):

        obs, info = env.reset()

        metrics = PaperMetrics()

        metrics.begin_episode(
            env.robot,
            env.command_manager,
        )

        done = False

        while not done:

            action, _ = model.predict(
                obs,
                deterministic=True,
            )

            (
                obs,
                reward,
                terminated,
                truncated,
                info,
            ) = env.step(action)

            metrics.update(
                env.robot,
                reward,
                terminated,
                env.command_manager,
            )

            done = terminated or truncated

        result = metrics.results()

        # Store episode-level data
        all_episode_results.append(
            [
                scenario_name,
                episode + 1,
                result["reward"],
                result["steps"],
                result["distance"],
                result["velocity"],
                result["fall"],
                result["success"],
                result["velocity_tracking_error"],
                result["contact_consistency"],
            ]
        )

        # Store scenario-level data
        rewards.append(result["reward"])
        lengths.append(result["steps"])
        distances.append(result["distance"])
        velocities.append(result["velocity"])
        falls.append(result["fall"])
        successes.append(result["success"])
        velocity_errors.append(
            result["velocity_tracking_error"]
        )
        contact_consistencies.append(
            result["contact_consistency"]
        )

    # ---------------------------------------------------------
    # Statistics
    # ---------------------------------------------------------

    result = {

        "reward_mean":
            float(np.mean(rewards)),

        "reward_std":
            float(np.std(rewards, ddof=1)),

        "length_mean":
            float(np.mean(lengths)),

        "length_std":
            float(np.std(lengths, ddof=1)),

        "distance_mean":
            float(np.mean(distances)),

        "distance_std":
            float(np.std(distances, ddof=1)),

        "velocity_mean":
            float(np.mean(velocities)),

        "velocity_std":
            float(np.std(velocities, ddof=1)),

        "fall_rate":
            float(100.0 * np.mean(falls)),

        "success_rate":
            float(100.0 * np.mean(successes)),

        "velocity_error_mean":
            float(np.mean(velocity_errors)),

        "velocity_error_std":
            float(np.std(velocity_errors, ddof=1)),

        "contact_consistency_mean":
            float(np.mean(contact_consistencies)),

        "contact_consistency_std":
            float(np.std(
                contact_consistencies,
                ddof=1,
            )),
    }

    scenario_results[scenario_name] = result


# =============================================================
# HEALTHY BASELINE
# =============================================================

healthy_reward = scenario_results["Healthy"]["reward_mean"]


# =============================================================
# SECOND PASS
# Calculate retention/degradation and print results
# =============================================================

for scenario_name, kwargs in SCENARIOS:

    result = scenario_results[scenario_name]

    reward = result["reward_mean"]

    # ---------------------------------------------------------
    # Reward retention
    #
    # Healthy = 100%
    #
    # >100% means fault episode reward was higher than
    # the Healthy evaluation.
    # ---------------------------------------------------------

    reward_retention = (
        100.0 * reward / healthy_reward
    )

    # ---------------------------------------------------------
    # Reward degradation
    #
    # Positive = performance degradation
    # Negative = fault reward higher than Healthy
    # ---------------------------------------------------------

    reward_degradation = (
        100.0
        * (healthy_reward - reward)
        / healthy_reward
    )

    # ---------------------------------------------------------
    # Add to result
    # ---------------------------------------------------------

    result["reward_retention"] = reward_retention
    result["reward_degradation"] = reward_degradation

    # ---------------------------------------------------------
    # Print
    # ---------------------------------------------------------

    print("\n" + "=" * 70)
    print(scenario_name)
    print("=" * 70)

    print(
        f"Reward      : "
        f"{result['reward_mean']:.2f} "
        f"± {result['reward_std']:.2f}"
    )

    print(
        f"Length      : "
        f"{result['length_mean']:.1f} "
        f"± {result['length_std']:.1f}"
    )

    print(
        f"Distance    : "
        f"{result['distance_mean']:.3f} "
        f"± {result['distance_std']:.3f} m"
    )

    print(
        f"Velocity    : "
        f"{result['velocity_mean']:.3f} "
        f"± {result['velocity_std']:.3f} m/s"
    )

    print(
        f"Fall Rate   : "
        f"{result['fall_rate']:.1f}%"
    )

    print(
        f"Survival    : "
        f"{result['success_rate']:.1f}%"
    )

    print(
        f"Reward Ret. : "
        f"{reward_retention:.2f}%"
    )

    print(
        f"Reward Deg. : "
        f"{reward_degradation:.2f}%"
    )

    print(
        f"Velocity Err: "
        f"{result['velocity_error_mean']:.4f} "
        f"± {result['velocity_error_std']:.4f} m/s"
    )

    print(
        f"Contact Cons: "
        f"{result['contact_consistency_mean']:.2f} "
        f"± {result['contact_consistency_std']:.2f}%"
    )


# =============================================================
# SAVE SUMMARY TABLE
# =============================================================

summary_path = (
    f"{OUTPUT_DIR}/summary_table.csv"
)


with open(
    summary_path,
    "w",
    newline="",
) as f:

    writer = csv.writer(f)

    writer.writerow(
        [
            "Scenario",
            "Reward_Mean",
            "Reward_STD",
            "EpisodeLength_Mean",
            "EpisodeLength_STD",
            "Distance_Mean_m",
            "Distance_STD_m",
            "Velocity_Mean_mps",
            "Velocity_STD_mps",
            "FallRate_percent",
            "SurvivalRate_percent",
            "RewardRetention_percent",
            "RewardDegradation_percent",
            "VelocityTrackingError_Mean_mps",
            "VelocityTrackingError_STD_mps",
            "ContactConsistency_Mean_percent",
            "ContactConsistency_STD_percent",
        ]
    )

    for scenario_name, kwargs in SCENARIOS:

        result = scenario_results[scenario_name]

        writer.writerow(
            [
                scenario_name,

                f"{result['reward_mean']:.4f}",
                f"{result['reward_std']:.4f}",

                f"{result['length_mean']:.4f}",
                f"{result['length_std']:.4f}",

                f"{result['distance_mean']:.6f}",
                f"{result['distance_std']:.6f}",

                f"{result['velocity_mean']:.6f}",
                f"{result['velocity_std']:.6f}",

                f"{result['fall_rate']:.4f}",
                f"{result['success_rate']:.4f}",

                f"{result['reward_retention']:.4f}",
                f"{result['reward_degradation']:.4f}",

                f"{result['velocity_error_mean']:.6f}",
                f"{result['velocity_error_std']:.6f}",

                f"{result['contact_consistency_mean']:.4f}",
                f"{result['contact_consistency_std']:.4f}",
            ]
        )


# =============================================================
# SAVE EPISODE-LEVEL DATA
# =============================================================

episode_path = (
    f"{OUTPUT_DIR}/episode_metrics.csv"
)


with open(
    episode_path,
    "w",
    newline="",
) as f:

    writer = csv.writer(f)

    writer.writerow(
        [
            "Scenario",
            "Episode",
            "Reward",
            "EpisodeLength",
            "Distance_m",
            "Velocity_mps",
            "Fall",
            "Survival",
            "VelocityTrackingError_mps",
            "ContactConsistency_percent",
        ]
    )

    writer.writerows(
        all_episode_results
    )


# =============================================================
# SAVE PAPER STATISTICS
# =============================================================

statistics_path = (
    f"{OUTPUT_DIR}/paper_statistics.txt"
)


with open(
    statistics_path,
    "w",
) as f:

    f.write(
        "FAULT-TOLERANT QUADRUPED LOCOMOTION\n"
    )

    f.write(
        "PAPER EVALUATION STATISTICS\n"
    )

    f.write(
        "=" * 70 + "\n\n"
    )

    f.write(
        f"Model: {MODEL_PATH}\n"
    )

    f.write(
        f"Episodes per scenario: {NUM_EPISODES}\n\n"
    )

    for scenario_name, kwargs in SCENARIOS:

        result = scenario_results[scenario_name]

        f.write(
            f"{scenario_name}\n"
        )

        f.write(
            f"Reward: "
            f"{result['reward_mean']:.2f} "
            f"+/- {result['reward_std']:.2f}\n"
        )

        f.write(
            f"Episode Length: "
            f"{result['length_mean']:.2f} "
            f"+/- {result['length_std']:.2f}\n"
        )

        f.write(
            f"Distance: "
            f"{result['distance_mean']:.4f} "
            f"+/- {result['distance_std']:.4f} m\n"
        )

        f.write(
            f"Velocity: "
            f"{result['velocity_mean']:.4f} "
            f"+/- {result['velocity_std']:.4f} m/s\n"
        )

        f.write(
            f"Fall Rate: "
            f"{result['fall_rate']:.2f}%\n"
        )

        f.write(
            f"Survival Rate: "
            f"{result['success_rate']:.2f}%\n"
        )

        f.write(
            f"Reward Retention: "
            f"{result['reward_retention']:.2f}%\n"
        )

        f.write(
            f"Reward Degradation: "
            f"{result['reward_degradation']:.2f}%\n"
        )

        f.write(
            f"Velocity Tracking Error: "
            f"{result['velocity_error_mean']:.4f} "
            f"+/- {result['velocity_error_std']:.4f} m/s\n"
        )

        f.write(
            f"Contact Consistency: "
            f"{result['contact_consistency_mean']:.2f} "
            f"+/- {result['contact_consistency_std']:.2f}%\n"
        )

        f.write("\n")


# =============================================================
# FINAL MESSAGE
# =============================================================

print("\n" + "=" * 70)
print("EVALUATION COMPLETED")
print("=" * 70)

print("\nSaved:")
print(summary_path)
print(episode_path)
print(statistics_path)
