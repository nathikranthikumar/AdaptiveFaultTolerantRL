"""
Four-policy 100-episode ablation evaluation for AdaptiveFaultTolerantRL.

Policies
--------
1. Matched Baseline PPO
2. Stage-1-only ablation
3. Stage-2-only ablation
4. Fault-Tolerant PPO V14

Primary evaluation
------------------
- 100 episodes per policy/condition
- Same episode randomization seeds for every policy
- Healthy + four complete single-leg failures
- Failure at exactly 250 control steps for fault conditions
- Fixed command velocity = 0.20 m/s
- Deterministic PPO inference
- Small randomized initial-state perturbations
- No random friction in primary evaluation
- No post-failure kick in primary evaluation
- Body-frame forward velocity for velocity and distance
- Episode-level raw CSV
- Mean, SD, and 95% CI
- Wilson 95% CI for fall/success rates
- Paired policy comparisons using the same episode seeds

This evaluator is intended to be the final ablation evaluation for the paper.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Sequence

import mujoco
import numpy as np
from stable_baselines3 import PPO

from environments.quadruped_env import QuadrupedEnv


# =============================================================================
# DEFAULT MODEL PATHS
# =============================================================================

DEFAULT_BASELINE = (
    "results/baseline_ppo_matched/seed_0/"
    "models/baseline_ppo_matched_seed_0.zip"
)

DEFAULT_STAGE1 = (
    "results/ablation_stage1_only/seed_0/"
    "models/ablation_stage1_only_seed_0.zip"
)

DEFAULT_STAGE2 = (
    "results/ablation_stage2_only/seed_0/"
    "models/ablation_stage2_only_seed_0.zip"
)

DEFAULT_V14 = (
    "results/adaptive_fault_tolerant_v14/seed_0/"
    "models/adaptive_fault_tolerant_v14_seed_0.zip"
)

DEFAULT_EPISODES = 100
DEFAULT_SEED = 12345
DEFAULT_OUTPUT = "results/final_100_ablation"

COMMAND_VELOCITY = 0.20
MAX_STEPS = 1000
FAILURE_STEP = 250

CONTROL_STEPS_PER_ENV_STEP = 10

LEG_JOINTS = {
    "FRONT_LEFT": [0, 1, 2],
    "FRONT_RIGHT": [3, 4, 5],
    "REAR_LEFT": [6, 7, 8],
    "REAR_RIGHT": [9, 10, 11],
}

CONDITIONS = [
    "HEALTHY",
    "FRONT_LEFT",
    "FRONT_RIGHT",
    "REAR_LEFT",
    "REAR_RIGHT",
]

POLICIES = [
    ("Matched Baseline PPO", "baseline"),
    ("Stage-1-only", "stage1"),
    ("Stage-2-only", "stage2"),
    ("Fault-Tolerant PPO V14", "v14"),
]


# =============================================================================
# INITIAL-STATE RANDOMIZATION
# =============================================================================

X_RANGE = 0.02
Y_RANGE = 0.02

JOINT_POS_STD = 0.015
LINEAR_VEL_STD = 0.01
ANGULAR_VEL_STD = 0.02
JOINT_VEL_STD = 0.03


@dataclass
class EpisodeRandomization:
    seed: int
    x_offset: float
    y_offset: float
    joint_position_noise: List[float]
    linear_velocity_noise: List[float]
    angular_velocity_noise: List[float]
    joint_velocity_noise: List[float]
    friction_scale: float
    kick_direction: int


@dataclass
class EpisodeResult:
    model: str
    policy_key: str
    condition: str
    episode: int
    episode_seed: int

    episode_length: int
    fall: int
    success: int

    post_failure_survival_steps: int

    pre_velocity_mean: float
    post_velocity_mean: float

    pre_distance: float
    post_distance: float

    cumulative_reward: float
    pre_reward: float
    post_reward: float

    min_height: float
    max_abs_roll_deg: float
    max_abs_pitch_deg: float

    pre_velocity_rmse: float
    post_velocity_rmse: float

    fault_applied: int


# =============================================================================
# STATISTICS
# =============================================================================

def mean_std(values: Sequence[float]) -> tuple[float, float]:
    a = np.asarray(values, dtype=float)

    if a.size == 0:
        return 0.0, 0.0

    mean = float(a.mean())

    if a.size == 1:
        return mean, 0.0

    return mean, float(a.std(ddof=1))


def ci95(values: Sequence[float]) -> tuple[float, float]:
    a = np.asarray(values, dtype=float)

    if a.size == 0:
        return 0.0, 0.0

    mean = float(a.mean())

    if a.size == 1:
        return mean, mean

    half_width = (
        1.96 * float(a.std(ddof=1)) / math.sqrt(a.size)
    )

    return mean - half_width, mean + half_width


def wilson(successes: int, total: int) -> tuple[float, float]:
    if total <= 0:
        return 0.0, 0.0

    z = 1.96
    p = successes / total

    denominator = 1.0 + z * z / total

    center = (
        p + z * z / (2.0 * total)
    ) / denominator

    margin = (
        z
        * math.sqrt(
            p * (1.0 - p) / total
            + z * z / (4.0 * total * total)
        )
        / denominator
    )

    return (
        max(0.0, center - margin),
        min(1.0, center + margin),
    )


# =============================================================================
# GEOMETRY / STATE HELPERS
# =============================================================================

def roll_pitch(robot) -> tuple[float, float]:
    q = np.asarray(
        robot.data.qpos[3:7],
        dtype=float,
    )

    rot = np.zeros(9, dtype=float)

    mujoco.mju_quat2Mat(
        rot,
        q,
    )

    R = rot.reshape(3, 3)

    roll = math.degrees(
        math.atan2(
            R[2, 1],
            R[2, 2],
        )
    )

    pitch = math.degrees(
        math.asin(
            np.clip(
                -R[2, 0],
                -1.0,
                1.0,
            )
        )
    )

    return float(roll), float(pitch)


def make_randomization(seed: int) -> EpisodeRandomization:
    rng = np.random.default_rng(seed)

    return EpisodeRandomization(
        seed=seed,
        x_offset=float(
            rng.uniform(
                -X_RANGE,
                X_RANGE,
            )
        ),
        y_offset=float(
            rng.uniform(
                -Y_RANGE,
                Y_RANGE,
            )
        ),
        joint_position_noise=rng.normal(
            0.0,
            JOINT_POS_STD,
            12,
        ).tolist(),
        linear_velocity_noise=rng.normal(
            0.0,
            LINEAR_VEL_STD,
            3,
        ).tolist(),
        angular_velocity_noise=rng.normal(
            0.0,
            ANGULAR_VEL_STD,
            3,
        ).tolist(),
        joint_velocity_noise=rng.normal(
            0.0,
            JOINT_VEL_STD,
            12,
        ).tolist(),
        friction_scale=float(
            rng.uniform(
                0.95,
                1.05,
            )
        ),
        kick_direction=int(
            rng.choice(
                [-1, 1]
            )
        ),
    )


def build_env() -> QuadrupedEnv:
    env = QuadrupedEnv(
        randomize_faults=False,
    )

    env.command_manager.set_fixed_command(
        COMMAND_VELOCITY
    )

    env.enable_mid_episode_fault = False

    return env


def apply_initial_randomization(
    env: QuadrupedEnv,
    randomization: EpisodeRandomization,
    random_friction: bool,
) -> None:

    robot = env.robot

    # Base position perturbation.
    robot.data.qpos[0] += (
        randomization.x_offset
    )

    robot.data.qpos[1] += (
        randomization.y_offset
    )

    # Joint position perturbation.
    noise = np.asarray(
        randomization.joint_position_noise,
        dtype=float,
    )

    proposed = (
        robot.data.qpos[7:19]
        + noise
    )

    for i in range(12):

        joint_id = int(
            robot.model.actuator_trnid[i, 0]
        )

        qpos_address = int(
            robot.model.jnt_qposadr[joint_id]
        )

        lower, upper = (
            robot.model.jnt_range[joint_id]
        )

        robot.data.qpos[qpos_address] = np.clip(
            proposed[i],
            lower,
            upper,
        )

    # Base linear velocity.
    robot.data.qvel[0:3] += np.asarray(
        randomization.linear_velocity_noise,
        dtype=float,
    )

    # Base angular velocity.
    robot.data.qvel[3:6] += np.asarray(
        randomization.angular_velocity_noise,
        dtype=float,
    )

    # Joint velocity.
    robot.data.qvel[6:18] += np.asarray(
        randomization.joint_velocity_noise,
        dtype=float,
    )

    if random_friction:
        robot.model.geom_friction[:, 0] *= (
            randomization.friction_scale
        )

    # Recompute MuJoCo derived quantities.
    mujoco.mj_forward(
        robot.model,
        robot.data,
    )


def configure_healthy(env: QuadrupedEnv) -> None:
    env.set_fault(
        fault_type="none"
    )

    env.failure_triggered = False
    env.failure_leg = None


def activate_failure(
    env: QuadrupedEnv,
    condition: str,
) -> None:

    if condition not in LEG_JOINTS:
        raise ValueError(
            f"Unknown failure condition: {condition}"
        )

    env.set_fault(
        fault_type="leg_dead",
        leg_joints=LEG_JOINTS[condition],
        severity=1.0,
    )

    env.failure_trigger_step = FAILURE_STEP
    env.failure_triggered = True
    env.failure_leg = condition

    actual_fault = getattr(
        env.fault_injector,
        "fault_type",
        None,
    )

    if actual_fault != "leg_dead":
        raise RuntimeError(
            f"Failed to configure {condition} leg_dead fault"
        )


# =============================================================================
# EPISODE EVALUATION
# =============================================================================

def run_episode(
    model,
    model_name: str,
    policy_key: str,
    condition: str,
    episode: int,
    randomization: EpisodeRandomization,
    random_friction: bool,
    post_failure_kick: bool,
    control_dt: float,
) -> EpisodeResult:

    env = build_env()

    try:

        # Reset first.
        obs, _ = env.reset(
            seed=randomization.seed
        )

        # Apply the same perturbation used for every policy
        # in this episode.
        apply_initial_randomization(
            env,
            randomization,
            random_friction,
        )

        # Ensure the episode starts healthy.
        configure_healthy(env)

        # IMPORTANT:
        # The initial state was modified after env.reset(), therefore
        # the policy observation must be regenerated.
        obs = env.observation_manager.get_observation()

        pre_velocity = []
        post_velocity = []

        pre_error = []
        post_error = []

        pre_distance = 0.0
        post_distance = 0.0

        total_reward = 0.0
        pre_reward = 0.0
        post_reward = 0.0

        min_height = float(
            env.robot.data.qpos[2]
        )

        max_abs_roll = 0.0
        max_abs_pitch = 0.0

        fault_applied = int(
            condition == "HEALTHY"
        )

        terminated = False
        truncated = False

        for step_index in range(MAX_STEPS):

            control_step = (
                step_index + 1
            )

            # -------------------------------------------------------------
            # Controlled complete-leg failure.
            # -------------------------------------------------------------

            if (
                condition != "HEALTHY"
                and control_step == FAILURE_STEP
                and not fault_applied
            ):

                activate_failure(
                    env,
                    condition,
                )

                fault_applied = 1

            # -------------------------------------------------------------
            # Policy action.
            # -------------------------------------------------------------

            action, _ = model.predict(
                obs,
                deterministic=True,
            )

            (
                obs,
                reward,
                terminated,
                truncated,
                _,
            ) = env.step(action)

            reward = float(reward)

            total_reward += reward

            vx = float(
                env.robot.get_base_body_velocity()[0]
            )

            roll, pitch = roll_pitch(
                env.robot
            )

            height = float(
                env.robot.data.qpos[2]
            )

            min_height = min(
                min_height,
                height,
            )

            max_abs_roll = max(
                max_abs_roll,
                abs(roll),
            )

            max_abs_pitch = max(
                max_abs_pitch,
                abs(pitch),
            )

            velocity_error = (
                vx - COMMAND_VELOCITY
            )

            # The failure step itself belongs to the post-failure window,
            # matching the existing final-100 evaluator.
            if control_step < FAILURE_STEP:

                pre_velocity.append(vx)
                pre_error.append(
                    velocity_error
                )

                pre_distance += (
                    vx * control_dt
                )

                pre_reward += reward

            else:

                post_velocity.append(vx)
                post_error.append(
                    velocity_error
                )

                post_distance += (
                    vx * control_dt
                )

                post_reward += reward

            # Optional stress test, disabled for primary evaluation.
            if (
                post_failure_kick
                and condition != "HEALTHY"
                and control_step
                == FAILURE_STEP + 25
            ):

                env.robot.data.qvel[1] += (
                    randomization.kick_direction
                    * 0.05
                )

                mujoco.mj_forward(
                    env.robot.model,
                    env.robot.data,
                )

            if terminated or truncated:
                break

        episode_length = (
            step_index + 1
        )

        fall = int(
            bool(
                terminated
                and not truncated
            )
        )

        success = int(
            bool(
                truncated
                and not terminated
                and episode_length >= MAX_STEPS
            )
        )

        post_survival = max(
            episode_length
            - FAILURE_STEP,
            0,
        )

        return EpisodeResult(
            model=model_name,
            policy_key=policy_key,
            condition=condition,
            episode=episode,
            episode_seed=randomization.seed,
            episode_length=episode_length,
            fall=fall,
            success=success,
            post_failure_survival_steps=post_survival,
            pre_velocity_mean=(
                float(np.mean(pre_velocity))
                if pre_velocity
                else 0.0
            ),
            post_velocity_mean=(
                float(np.mean(post_velocity))
                if post_velocity
                else 0.0
            ),
            pre_distance=float(
                pre_distance
            ),
            post_distance=float(
                post_distance
            ),
            cumulative_reward=float(
                total_reward
            ),
            pre_reward=float(
                pre_reward
            ),
            post_reward=float(
                post_reward
            ),
            min_height=float(
                min_height
            ),
            max_abs_roll_deg=float(
                max_abs_roll
            ),
            max_abs_pitch_deg=float(
                max_abs_pitch
            ),
            pre_velocity_rmse=float(
                np.sqrt(
                    np.mean(
                        np.square(
                            pre_error
                        )
                    )
                )
                if pre_error
                else 0.0
            ),
            post_velocity_rmse=float(
                np.sqrt(
                    np.mean(
                        np.square(
                            post_error
                        )
                    )
                )
                if post_error
                else 0.0
            ),
            fault_applied=int(
                fault_applied
            ),
        )

    finally:
        env.close()


# =============================================================================
# AGGREGATION
# =============================================================================

def aggregate(
    results: List[EpisodeResult],
) -> List[Dict]:

    groups: Dict[
        tuple[str, str],
        List[EpisodeResult],
    ] = {}

    for result in results:

        groups.setdefault(
            (
                result.model,
                result.condition,
            ),
            [],
        ).append(result)

    metrics = [
        "episode_length",
        "post_failure_survival_steps",
        "pre_velocity_mean",
        "post_velocity_mean",
        "pre_distance",
        "post_distance",
        "cumulative_reward",
        "pre_reward",
        "post_reward",
        "min_height",
        "max_abs_roll_deg",
        "max_abs_pitch_deg",
        "pre_velocity_rmse",
        "post_velocity_rmse",
    ]

    rows = []

    for (
        model,
        condition,
    ), group in groups.items():

        policy_key = group[0].policy_key

        row = {
            "model": model,
            "policy_key": policy_key,
            "condition": condition,
            "episodes": len(group),
        }

        for metric in metrics:

            values = [
                getattr(
                    result,
                    metric,
                )
                for result in group
            ]

            mean, std = mean_std(
                values
            )

            ci_low, ci_high = ci95(
                values
            )

            row[
                f"{metric}_mean"
            ] = mean

            row[
                f"{metric}_std"
            ] = std

            row[
                f"{metric}_ci95_low"
            ] = ci_low

            row[
                f"{metric}_ci95_high"
            ] = ci_high

        falls = sum(
            result.fall
            for result in group
        )

        successes = sum(
            result.success
            for result in group
        )

        n = len(group)

        fall_low, fall_high = wilson(
            falls,
            n,
        )

        success_low, success_high = wilson(
            successes,
            n,
        )

        row.update(
            {
                "falls": falls,
                "fall_rate_percent": (
                    100.0 * falls / n
                ),
                "fall_ci95_low_percent": (
                    100.0 * fall_low
                ),
                "fall_ci95_high_percent": (
                    100.0 * fall_high
                ),
                "successes": successes,
                "success_rate_percent": (
                    100.0 * successes / n
                ),
                "success_ci95_low_percent": (
                    100.0 * success_low
                ),
                "success_ci95_high_percent": (
                    100.0 * success_high
                ),
                "fault_applied_episodes": sum(
                    result.fault_applied
                    for result in group
                ),
            }
        )

        rows.append(row)

    return rows


def write_csv(
    path: Path,
    rows: List[Dict],
) -> None:

    if not rows:
        return

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with path.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=list(
                rows[0].keys()
            ),
        )

        writer.writeheader()
        writer.writerows(rows)


# =============================================================================
# PAIRED COMPARISON
# =============================================================================

def paired_comparisons(
    results: List[EpisodeResult],
) -> List[Dict]:

    by_key = {
        (
            result.policy_key,
            result.condition,
            result.episode,
        ): result
        for result in results
    }

    comparison_specs = [
        (
            "Matched Baseline PPO",
            "baseline",
        ),
        (
            "Stage-1-only",
            "stage1",
        ),
        (
            "Stage-2-only",
            "stage2",
        ),
        (
            "Fault-Tolerant PPO V14",
            "v14",
        ),
    ]

    # All comparisons are relative to V14.
    other_policies = [
        ("Matched Baseline PPO", "baseline"),
        ("Stage-1-only", "stage1"),
        ("Stage-2-only", "stage2"),
    ]

    metrics = [
        "episode_length",
        "post_failure_survival_steps",
        "pre_velocity_mean",
        "post_velocity_mean",
        "pre_distance",
        "post_distance",
        "cumulative_reward",
        "min_height",
        "max_abs_roll_deg",
        "max_abs_pitch_deg",
        "pre_velocity_rmse",
        "post_velocity_rmse",
    ]

    rows = []

    for condition in CONDITIONS:

        for other_name, other_key in other_policies:

            v14_name = "Fault-Tolerant PPO V14"

            for metric in metrics:

                differences = []

                for episode in range(
                    1,
                    max(
                        [
                            result.episode
                            for result in results
                            if result.condition == condition
                        ],
                        default=0,
                    ) + 1,
                ):

                    other = by_key.get(
                        (
                            other_key,
                            condition,
                            episode,
                        )
                    )

                    v14 = by_key.get(
                        (
                            "v14",
                            condition,
                            episode,
                        )
                    )

                    if (
                        other is None
                        or v14 is None
                    ):
                        continue

                    differences.append(
                        float(
                            getattr(
                                v14,
                                metric,
                            )
                        )
                        - float(
                            getattr(
                                other,
                                metric,
                            )
                        )
                    )

                mean_diff, std_diff = mean_std(
                    differences
                )

                ci_low, ci_high = ci95(
                    differences
                )

                rows.append(
                    {
                        "condition": condition,
                        "comparison": (
                            f"{v14_name} - "
                            f"{other_name}"
                        ),
                        "other_policy": other_name,
                        "metric": metric,
                        "episodes": len(
                            differences
                        ),
                        "mean_difference": mean_diff,
                        "std_difference": std_diff,
                        "ci95_low": ci_low,
                        "ci95_high": ci_high,
                    }
                )

    return rows


# =============================================================================
# PAPER-READY SUMMARY TABLE
# =============================================================================

def build_comparison_table(
    summary: List[Dict],
) -> List[Dict]:

    lookup = {
        (
            row["policy_key"],
            row["condition"],
        ): row
        for row in summary
    }

    rows = []

    for condition in CONDITIONS:

        row = {
            "condition": condition,
        }

        for policy_key in [
            "baseline",
            "stage1",
            "stage2",
            "v14",
        ]:

            data = lookup[
                (
                    policy_key,
                    condition,
                )
            ]

            prefix = {
                "baseline": "baseline",
                "stage1": "stage1_only",
                "stage2": "stage2_only",
                "v14": "v14",
            }[policy_key]

            row[
                f"{prefix}_fall_rate_percent"
            ] = data[
                "fall_rate_percent"
            ]

            row[
                f"{prefix}_success_rate_percent"
            ] = data[
                "success_rate_percent"
            ]

            row[
                f"{prefix}_episode_length_mean"
            ] = data[
                "episode_length_mean"
            ]

            row[
                f"{prefix}_post_survival_mean"
            ] = data[
                "post_failure_survival_steps_mean"
            ]

            row[
                f"{prefix}_post_velocity_mean"
            ] = data[
                "post_velocity_mean_mean"
            ]

            row[
                f"{prefix}_post_velocity_ci95_low"
            ] = data[
                "post_velocity_mean_ci95_low"
            ]

            row[
                f"{prefix}_post_velocity_ci95_high"
            ] = data[
                "post_velocity_mean_ci95_high"
            ]

            row[
                f"{prefix}_post_distance_mean"
            ] = data[
                "post_distance_mean"
            ]

            row[
                f"{prefix}_reward_mean"
            ] = data[
                "cumulative_reward_mean"
            ]

        rows.append(row)

    return rows


# =============================================================================
# DISPLAY
# =============================================================================

def print_summary(
    summary: List[Dict],
) -> None:

    lookup = {
        (
            row["policy_key"],
            row["condition"],
        ): row
        for row in summary
    }

    print()
    print("=" * 190)
    print("FOUR-POLICY 100-EPISODE ABLATION EVALUATION")
    print("=" * 190)

    print(
        f"{'Policy':<24}"
        f"{'Condition':<17}"
        f"{'N':>5}"
        f"{'Len':>10}"
        f"{'Pre-V':>10}"
        f"{'Post-V':>10}"
        f"{'Post-D':>10}"
        f"{'Post-Surv':>12}"
        f"{'Fall %':>10}"
        f"{'Success %':>12}"
    )

    print("-" * 190)

    for model_name, policy_key in POLICIES:

        for condition in CONDITIONS:

            row = lookup[
                (
                    policy_key,
                    condition,
                )
            ]

            print(
                f"{model_name:<24}"
                f"{condition:<17}"
                f"{row['episodes']:>5}"
                f"{row['episode_length_mean']:>10.2f}"
                f"{row['pre_velocity_mean_mean']:>10.3f}"
                f"{row['post_velocity_mean_mean']:>10.3f}"
                f"{row['post_distance_mean']:>10.3f}"
                f"{row['post_failure_survival_steps_mean']:>12.2f}"
                f"{row['fall_rate_percent']:>10.2f}"
                f"{row['success_rate_percent']:>12.2f}"
            )

    print("=" * 190)


def print_pooled_fault_summary(
    summary: List[Dict],
) -> None:

    print()
    print("=" * 100)
    print("POOLED FAULT-CONDITION SURVIVAL")
    print("=" * 100)

    for model_name, policy_key in POLICIES:

        fault_rows = [
            row
            for row in summary
            if (
                row["policy_key"] == policy_key
                and row["condition"] != "HEALTHY"
            )
        ]

        falls = sum(
            row["falls"]
            for row in fault_rows
        )

        successes = sum(
            row["successes"]
            for row in fault_rows
        )

        n = sum(
            row["episodes"]
            for row in fault_rows
        )

        survival = (
            100.0
            * successes
            / n
            if n > 0
            else 0.0
        )

        fall_rate = (
            100.0
            * falls
            / n
            if n > 0
            else 0.0
        )

        print(
            f"{model_name:<24}"
            f"N={n:<4d}"
            f" Survived={successes:<4d}"
            f" Falls={falls:<4d}"
            f" Full-horizon survival={survival:6.2f}%"
            f" Fall rate={fall_rate:6.2f}%"
        )

    print("=" * 100)


# =============================================================================
# MAIN
# =============================================================================

def main() -> None:

    parser = argparse.ArgumentParser(
        description=(
            "Evaluate baseline, Stage-1-only, Stage-2-only, "
            "and V14 policies under identical 100-episode conditions."
        )
    )

    parser.add_argument(
        "--baseline",
        default=DEFAULT_BASELINE,
    )

    parser.add_argument(
        "--stage1",
        default=DEFAULT_STAGE1,
    )

    parser.add_argument(
        "--stage2",
        default=DEFAULT_STAGE2,
    )

    parser.add_argument(
        "--v14",
        default=DEFAULT_V14,
    )

    parser.add_argument(
        "--episodes",
        type=int,
        default=DEFAULT_EPISODES,
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_SEED,
    )

    parser.add_argument(
        "--output",
        default=DEFAULT_OUTPUT,
    )

    parser.add_argument(
        "--no-random-initial",
        action="store_true",
        help=(
            "Disable the small initial-state perturbations."
        ),
    )

    parser.add_argument(
        "--random-friction",
        action="store_true",
        help=(
            "Enable optional friction perturbation. "
            "Do not use for the primary paper comparison."
        ),
    )

    parser.add_argument(
        "--post-failure-kick",
        action="store_true",
        help=(
            "Enable optional lateral kick after failure. "
            "Do not use for the primary paper comparison."
        ),
    )

    args = parser.parse_args()

    if args.episodes <= 0:
        raise ValueError(
            "--episodes must be > 0"
        )

    model_paths = {
        "baseline": args.baseline,
        "stage1": args.stage1,
        "stage2": args.stage2,
        "v14": args.v14,
    }

    for key, path in model_paths.items():

        if not Path(path).exists():
            raise FileNotFoundError(
                f"{key} model not found: {path}"
            )

    output_dir = Path(
        args.output
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    # -------------------------------------------------------------------------
    # Determine control timestep from MuJoCo model.
    # -------------------------------------------------------------------------

    timing_env = build_env()

    try:

        physics_dt = float(
            timing_env.robot.model.opt.timestep
        )

    finally:

        timing_env.close()

    control_dt = (
        physics_dt
        * CONTROL_STEPS_PER_ENV_STEP
    )

    failure_time = (
        FAILURE_STEP
        * control_dt
    )

    # -------------------------------------------------------------------------
    # Generate ONE shared randomization set.
    # Every policy sees exactly the same episode seeds and perturbations.
    # -------------------------------------------------------------------------

    randomizations = [
        make_randomization(
            args.seed + i
        )
        for i in range(
            args.episodes
        )
    ]

    if args.no_random_initial:

        for randomization in randomizations:

            randomization.x_offset = 0.0
            randomization.y_offset = 0.0

            randomization.joint_position_noise = (
                [0.0] * 12
            )

            randomization.linear_velocity_noise = (
                [0.0] * 3
            )

            randomization.angular_velocity_noise = (
                [0.0] * 3
            )

            randomization.joint_velocity_noise = (
                [0.0] * 12
            )

    # -------------------------------------------------------------------------
    # Header
    # -------------------------------------------------------------------------

    print()
    print("=" * 100)
    print("FOUR-POLICY 100-EPISODE ABLATION EVALUATION")
    print("=" * 100)

    print(
        f"Matched baseline     : {args.baseline}"
    )

    print(
        f"Stage-1-only         : {args.stage1}"
    )

    print(
        f"Stage-2-only         : {args.stage2}"
    )

    print(
        f"V14                  : {args.v14}"
    )

    print(
        f"Episodes/condition   : {args.episodes}"
    )

    print(
        f"Master seed          : {args.seed}"
    )

    print(
        f"Command velocity     : {COMMAND_VELOCITY:.3f} m/s"
    )

    print(
        f"Physics timestep     : {physics_dt:.4f} s"
    )

    print(
        f"Control timestep     : {control_dt:.4f} s"
    )

    print(
        f"Failure step         : {FAILURE_STEP}"
    )

    print(
        f"Failure time         : {failure_time:.3f} s"
    )

    print(
        f"Random initial state : {not args.no_random_initial}"
    )

    print(
        f"Random friction     : {args.random_friction}"
    )

    print(
        f"Post-failure kick   : {args.post_failure_kick}"
    )

    print("=" * 100)

    # -------------------------------------------------------------------------
    # Load models.
    # -------------------------------------------------------------------------

    models = {
        "baseline": PPO.load(
            args.baseline,
            device="cpu",
        ),
        "stage1": PPO.load(
            args.stage1,
            device="cpu",
        ),
        "stage2": PPO.load(
            args.stage2,
            device="cpu",
        ),
        "v14": PPO.load(
            args.v14,
            device="cpu",
        ),
    }

    display_names = {
        "baseline": "Matched Baseline PPO",
        "stage1": "Stage-1-only",
        "stage2": "Stage-2-only",
        "v14": "Fault-Tolerant PPO V14",
    }

    # -------------------------------------------------------------------------
    # Evaluate all policies under exactly the same randomizations.
    # -------------------------------------------------------------------------

    results: List[EpisodeResult] = []

    for _, policy_key in POLICIES:

        model = models[policy_key]
        model_name = display_names[policy_key]

        print()
        print(
            f"Running {model_name} ..."
        )

        for condition in CONDITIONS:

            print(
                f"  {condition}: ",
                end="",
                flush=True,
            )

            for episode_index, randomization in enumerate(
                randomizations,
                start=1,
            ):

                result = run_episode(
                    model=model,
                    model_name=model_name,
                    policy_key=policy_key,
                    condition=condition,
                    episode=episode_index,
                    randomization=randomization,
                    random_friction=args.random_friction,
                    post_failure_kick=args.post_failure_kick,
                    control_dt=control_dt,
                )

                results.append(result)

                if (
                    episode_index % 10 == 0
                    or episode_index
                    == len(randomizations)
                ):

                    print(
                        f"{episode_index}/{len(randomizations)}",
                        end=" ",
                        flush=True,
                    )

            print()

    # -------------------------------------------------------------------------
    # Aggregate statistics.
    # -------------------------------------------------------------------------

    summary = aggregate(
        results
    )

    paper_comparison = build_comparison_table(
        summary
    )

    paired = paired_comparisons(
        results
    )

    # -------------------------------------------------------------------------
    # Save raw episode results.
    # -------------------------------------------------------------------------

    write_csv(
        output_dir / "raw_episode_metrics.csv",
        [
            asdict(result)
            for result in results
        ],
    )

    # -------------------------------------------------------------------------
    # Save summary.
    # -------------------------------------------------------------------------

    write_csv(
        output_dir / "summary_by_policy_condition.csv",
        summary,
    )

    # -------------------------------------------------------------------------
    # Save compact paper comparison table.
    # -------------------------------------------------------------------------

    write_csv(
        output_dir / "ablation_comparison.csv",
        paper_comparison,
    )

    # -------------------------------------------------------------------------
    # Save paired comparisons.
    # -------------------------------------------------------------------------

    write_csv(
        output_dir / "paired_v14_comparisons.csv",
        paired,
    )

    # -------------------------------------------------------------------------
    # Save evaluation configuration.
    # -------------------------------------------------------------------------

    config = {
        "evaluation_type": (
            "four_policy_ablation"
        ),
        "models": model_paths,
        "episodes_per_condition": args.episodes,
        "conditions": CONDITIONS,
        "master_seed": args.seed,
        "shared_episode_seeds": True,
        "command_velocity_mps": COMMAND_VELOCITY,
        "max_steps": MAX_STEPS,
        "failure_step": FAILURE_STEP,
        "physics_timestep_s": physics_dt,
        "control_timestep_s": control_dt,
        "failure_time_s": failure_time,
        "deterministic_inference": True,
        "random_initial_state": (
            not args.no_random_initial
        ),
        "random_friction": args.random_friction,
        "post_failure_kick": args.post_failure_kick,
        "initial_x_y_range_m": [
            X_RANGE,
            Y_RANGE,
        ],
        "initial_joint_position_std_rad": (
            JOINT_POS_STD
        ),
        "initial_linear_velocity_std_mps": (
            LINEAR_VEL_STD
        ),
        "initial_angular_velocity_std_rads": (
            ANGULAR_VEL_STD
        ),
        "initial_joint_velocity_std_rads": (
            JOINT_VEL_STD
        ),
        "policies": [
            {
                "policy_key": policy_key,
                "model_name": model_name,
            }
            for model_name, policy_key in POLICIES
        ],
    }

    (
        output_dir
        / "evaluation_config.json"
    ).write_text(
        json.dumps(
            config,
            indent=2,
        ),
        encoding="utf-8",
    )

    (
        output_dir
        / "evaluation_config.txt"
    ).write_text(
        "\n".join(
            f"{key}: {value}"
            for key, value in config.items()
        )
        + "\n",
        encoding="utf-8",
    )

    # -------------------------------------------------------------------------
    # Print results.
    # -------------------------------------------------------------------------

    print_summary(
        summary
    )

    print_pooled_fault_summary(
        summary
    )

    print()
    print("=" * 100)
    print("SAVED")
    print("=" * 100)

    print(
        output_dir
        / "raw_episode_metrics.csv"
    )

    print(
        output_dir
        / "summary_by_policy_condition.csv"
    )

    print(
        output_dir
        / "ablation_comparison.csv"
    )

    print(
        output_dir
        / "paired_v14_comparisons.csv"
    )

    print(
        output_dir
        / "evaluation_config.json"
    )

    print(
        output_dir
        / "evaluation_config.txt"
    )

    print("=" * 100)


if __name__ == "__main__":
    main()
