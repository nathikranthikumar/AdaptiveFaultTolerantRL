"""
Final 100-episode matched evaluation for AdaptiveFaultTolerantRL.

Primary evaluation:
  * 100 episodes per condition
  * Healthy + four complete single-leg failures
  * same deterministic policy inference
  * same episode randomization seeds for both models
  * small randomized initial-state perturbations
  * body-frame forward velocity for distance integration
  * episode-level raw CSV + aggregated mean/SD/95% CI

Optional stress flags:
  --random-friction
  --post-failure-kick
These are not enabled by default so the primary comparison remains a
fault-response evaluation rather than an additional robustness stress test.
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

DEFAULT_BASELINE = (
    "results/baseline_ppo_matched/seed_0/"
    "models/baseline_ppo_matched_seed_0.zip"
)
DEFAULT_FAULT = (
    "results/adaptive_fault_tolerant_v14/seed_0/"
    "models/adaptive_fault_tolerant_v14_seed_0.zip"
)
DEFAULT_EPISODES = 100
DEFAULT_SEED = 12345
OUTPUT_DIR = "results/final_100_eval"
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

# Deliberately small initial-state perturbations.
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


def mean_std(values: Sequence[float]) -> tuple[float, float]:
    a = np.asarray(values, dtype=float)
    if a.size == 0:
        return 0.0, 0.0
    return float(a.mean()), float(a.std(ddof=1)) if a.size > 1 else 0.0


def ci95(values: Sequence[float]) -> tuple[float, float]:
    a = np.asarray(values, dtype=float)
    if a.size == 0:
        return 0.0, 0.0
    m = float(a.mean())
    if a.size == 1:
        return m, m
    h = 1.96 * float(a.std(ddof=1)) / math.sqrt(a.size)
    return m - h, m + h


def wilson(successes: int, total: int) -> tuple[float, float]:
    if total <= 0:
        return 0.0, 0.0
    z = 1.96
    p = successes / total
    den = 1.0 + z * z / total
    center = (p + z * z / (2 * total)) / den
    margin = z * math.sqrt(
        p * (1 - p) / total + z * z / (4 * total * total)
    ) / den
    return max(0.0, center - margin), min(1.0, center + margin)


def roll_pitch(robot) -> tuple[float, float]:
    q = np.asarray(robot.data.qpos[3:7], dtype=float)
    rot = np.zeros(9, dtype=float)
    mujoco.mju_quat2Mat(rot, q)
    R = rot.reshape(3, 3)
    roll = math.degrees(math.atan2(R[2, 1], R[2, 2]))
    pitch = math.degrees(math.asin(np.clip(-R[2, 0], -1.0, 1.0)))
    return float(roll), float(pitch)


def make_randomization(seed: int) -> EpisodeRandomization:
    rng = np.random.default_rng(seed)
    return EpisodeRandomization(
        seed=seed,
        x_offset=float(rng.uniform(-X_RANGE, X_RANGE)),
        y_offset=float(rng.uniform(-Y_RANGE, Y_RANGE)),
        joint_position_noise=rng.normal(0, JOINT_POS_STD, 12).tolist(),
        linear_velocity_noise=rng.normal(0, LINEAR_VEL_STD, 3).tolist(),
        angular_velocity_noise=rng.normal(0, ANGULAR_VEL_STD, 3).tolist(),
        joint_velocity_noise=rng.normal(0, JOINT_VEL_STD, 12).tolist(),
        friction_scale=float(rng.uniform(0.95, 1.05)),
        kick_direction=int(rng.choice([-1, 1])),
    )


def build_env() -> QuadrupedEnv:
    env = QuadrupedEnv(randomize_faults=False)
    env.command_manager.set_fixed_command(COMMAND_VELOCITY)
    env.enable_mid_episode_fault = False
    return env


def apply_initial_randomization(env, r: EpisodeRandomization, random_friction: bool) -> None:
    robot = env.robot
    robot.data.qpos[0] += r.x_offset
    robot.data.qpos[1] += r.y_offset

    proposed = robot.data.qpos[7:19] + np.asarray(r.joint_position_noise)
    for i in range(12):
        jid = int(robot.model.actuator_trnid[i, 0])
        qadr = int(robot.model.jnt_qposadr[jid])
        lo, hi = robot.model.jnt_range[jid]
        robot.data.qpos[qadr] = np.clip(proposed[i], lo, hi)

    robot.data.qvel[0:3] += np.asarray(r.linear_velocity_noise)
    robot.data.qvel[3:6] += np.asarray(r.angular_velocity_noise)
    robot.data.qvel[6:18] += np.asarray(r.joint_velocity_noise)

    if random_friction:
        robot.model.geom_friction[:, 0] *= r.friction_scale

    mujoco.mj_forward(robot.model, robot.data)


def configure_healthy(env) -> None:
    env.set_fault(fault_type="none")
    env.failure_triggered = False
    env.failure_leg = None


def activate_failure(env, condition: str) -> None:
    env.set_fault(
        fault_type="leg_dead",
        leg_joints=LEG_JOINTS[condition],
        severity=1.0,
    )

    env.failure_trigger_step = FAILURE_STEP
    env.failure_triggered = True
    env.failure_leg = condition
    if getattr(env.fault_injector, "fault_type", None) != "leg_dead":
        raise RuntimeError(f"Failed to configure {condition} leg_dead fault")


def run_episode(model, model_name: str, condition: str, episode: int,
                r: EpisodeRandomization, random_friction: bool,
                post_failure_kick: bool, control_dt: float) -> EpisodeResult:
    env = build_env()
    try:
        obs, _ = env.reset(seed=r.seed)
        apply_initial_randomization(env, r, random_friction)
        configure_healthy(env)
        # Recompute observation after modifying MuJoCo state.
        obs = env.observation_manager.get_observation()

        pre_v, post_v = [], []
        pre_err, post_err = [], []
        pre_dist = post_dist = 0.0
        total_reward = pre_reward = post_reward = 0.0
        min_height = float(env.robot.data.qpos[2])
        max_roll = max_pitch = 0.0
        fault_applied = condition == "HEALTHY"
        terminated = truncated = False

        for step_index in range(MAX_STEPS):
            control_step = step_index + 1

            if condition != "HEALTHY" and control_step == FAILURE_STEP and not fault_applied:
                activate_failure(env, condition)
                fault_applied = True

            action, _ = model.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, _ = env.step(action)
            reward = float(reward)
            total_reward += reward

            vx = float(env.robot.get_base_body_velocity()[0])
            roll, pitch = roll_pitch(env.robot)
            height = float(env.robot.data.qpos[2])
            min_height = min(min_height, height)
            max_roll = max(max_roll, abs(roll))
            max_pitch = max(max_pitch, abs(pitch))
            err = vx - COMMAND_VELOCITY

            # Split every episode into the same two temporal windows.
            # For HEALTHY, the second window is a post-evaluation window,
            # not a post-failure window. This keeps the healthy row directly
            # comparable with the fault conditions without pretending a fault
            # occurred.
            if control_step < FAILURE_STEP:
                pre_v.append(vx)
                pre_err.append(err)
                pre_dist += vx * control_dt
                pre_reward += reward
            else:
                post_v.append(vx)
                post_err.append(err)
                post_dist += vx * control_dt
                post_reward += reward

            if post_failure_kick and condition != "HEALTHY" and control_step == FAILURE_STEP + 25:
                env.robot.data.qvel[1] += r.kick_direction * 0.05
                mujoco.mj_forward(env.robot.model, env.robot.data)

            if terminated or truncated:
                break

        length = step_index + 1
        fall = int(bool(terminated and not truncated))
        success = int(bool(truncated and not terminated and length >= MAX_STEPS))
        # Number of steps in the post-evaluation/post-failure window.
        post_survival = max(length - FAILURE_STEP, 0)

        return EpisodeResult(
            model=model_name,
            condition=condition,
            episode=episode,
            episode_seed=r.seed,
            episode_length=length,
            fall=fall,
            success=success,
            post_failure_survival_steps=post_survival,
            pre_velocity_mean=float(np.mean(pre_v)) if pre_v else 0.0,
            post_velocity_mean=float(np.mean(post_v)) if post_v else 0.0,
            pre_distance=float(pre_dist),
            post_distance=float(post_dist),
            cumulative_reward=float(total_reward),
            pre_reward=float(pre_reward),
            post_reward=float(post_reward),
            min_height=float(min_height),
            max_abs_roll_deg=float(max_roll),
            max_abs_pitch_deg=float(max_pitch),
            pre_velocity_rmse=float(np.sqrt(np.mean(np.square(pre_err)))) if pre_err else 0.0,
            post_velocity_rmse=float(np.sqrt(np.mean(np.square(post_err)))) if post_err else 0.0,
            fault_applied=int(fault_applied),
        )
    finally:
        env.close()


def aggregate(results: List[EpisodeResult]) -> List[Dict]:
    groups: Dict[tuple[str, str], List[EpisodeResult]] = {}
    for r in results:
        groups.setdefault((r.model, r.condition), []).append(r)

    metrics = [
        "episode_length", "post_failure_survival_steps",
        "pre_velocity_mean", "post_velocity_mean", "pre_distance", "post_distance",
        "cumulative_reward", "pre_reward", "post_reward", "min_height",
        "max_abs_roll_deg", "max_abs_pitch_deg", "pre_velocity_rmse", "post_velocity_rmse",
    ]
    out = []
    for (model, condition), group in groups.items():
        row = {"model": model, "condition": condition, "episodes": len(group)}
        for metric in metrics:
            vals = [getattr(r, metric) for r in group]
            m, s = mean_std(vals)
            lo, hi = ci95(vals)
            row[f"{metric}_mean"] = m
            row[f"{metric}_std"] = s
            row[f"{metric}_ci95_low"] = lo
            row[f"{metric}_ci95_high"] = hi

        falls = sum(r.fall for r in group)
        successes = sum(r.success for r in group)
        n = len(group)
        f_lo, f_hi = wilson(falls, n)
        s_lo, s_hi = wilson(successes, n)
        row.update({
            "falls": falls,
            "fall_rate_percent": 100.0 * falls / n,
            "fall_ci95_low_percent": 100.0 * f_lo,
            "fall_ci95_high_percent": 100.0 * f_hi,
            "successes": successes,
            "success_rate_percent": 100.0 * successes / n,
            "success_ci95_low_percent": 100.0 * s_lo,
            "success_ci95_high_percent": 100.0 * s_hi,
            "fault_applied_episodes": sum(r.fault_applied for r in group),
        })
        out.append(row)
    return out


def write_csv(path: Path, rows: List[Dict]) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def print_summary(summary: List[Dict]) -> None:
    print("\n" + "=" * 155)
    print("FINAL 100-EPISODE MATCHED EVALUATION")
    print("=" * 155)
    print(f"{'Model':<24}{'Condition':<18}{'N':>5}{'Len':>10}{'Pre-V':>10}{'Post-V':>10}{'Pre-D':>10}{'Post-D':>10}{'Post-Surv':>12}{'Fall %':>10}{'Success %':>12}")
    print("-" * 155)
    for r in summary:
        print(
            f"{r['model']:<24}{r['condition']:<18}{r['episodes']:>5}"
            f"{r['episode_length_mean']:>10.2f}"
            f"{r['pre_velocity_mean_mean']:>10.3f}"
            f"{r['post_velocity_mean_mean']:>10.3f}"
            f"{r['pre_distance_mean']:>10.3f}"
            f"{r['post_distance_mean']:>10.3f}"
            f"{r['post_failure_survival_steps_mean']:>12.2f}"
            f"{r['fall_rate_percent']:>10.2f}"
            f"{r['success_rate_percent']:>12.2f}"
        )
    print("=" * 155)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--baseline", default=DEFAULT_BASELINE)
    p.add_argument("--fault", default=DEFAULT_FAULT)
    p.add_argument("--episodes", type=int, default=DEFAULT_EPISODES)
    p.add_argument("--seed", type=int, default=DEFAULT_SEED)
    p.add_argument("--output", default=OUTPUT_DIR)
    p.add_argument("--no-random-initial", action="store_true")
    p.add_argument("--random-friction", action="store_true")
    p.add_argument("--post-failure-kick", action="store_true")
    args = p.parse_args()

    if args.episodes <= 0:
        raise ValueError("--episodes must be > 0")
    if not Path(args.baseline).exists():
        raise FileNotFoundError(f"Baseline model not found: {args.baseline}")
    if not Path(args.fault).exists():
        raise FileNotFoundError(f"Fault-tolerant model not found: {args.fault}")

    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)

    timing_env = build_env()
    try:
        physics_dt = float(timing_env.robot.model.opt.timestep)
    finally:
        timing_env.close()
    control_dt = physics_dt * CONTROL_STEPS_PER_ENV_STEP

    randomizations = [make_randomization(args.seed + i) for i in range(args.episodes)]
    if args.no_random_initial:
        for r in randomizations:
            r.x_offset = r.y_offset = 0.0
            r.joint_position_noise = [0.0] * 12
            r.linear_velocity_noise = [0.0] * 3
            r.angular_velocity_noise = [0.0] * 3
            r.joint_velocity_noise = [0.0] * 12

    print("=" * 100)
    print("FINAL 100-EPISODE MATCHED EVALUATION")
    print("=" * 100)
    print(f"Baseline             : {args.baseline}")
    print(f"Fault-tolerant V14   : {args.fault}")
    print(f"Episodes/condition   : {args.episodes}")
    print(f"Master seed           : {args.seed}")
    print(f"Command velocity      : {COMMAND_VELOCITY:.3f} m/s")
    print(f"Physics timestep      : {physics_dt:.4f} s")
    print(f"Control timestep      : {control_dt:.4f} s")
    print(f"Failure step          : {FAILURE_STEP}")
    print(f"Failure time          : {FAILURE_STEP * control_dt:.3f} s")
    print(f"Random initial state  : {not args.no_random_initial}")
    print(f"Random friction       : {args.random_friction}")
    print(f"Post-failure kick     : {args.post_failure_kick}")
    print("=" * 100)

    baseline_model = PPO.load(args.baseline, device="cpu")
    fault_model = PPO.load(args.fault, device="cpu")

    results = []
    for model, name in [
        (baseline_model, "Matched Baseline PPO"),
        (fault_model, "Fault-Tolerant PPO V14"),
    ]:
        print(f"\nRunning {name} ...")
        for condition in CONDITIONS:
            print(f"  {condition}: ", end="", flush=True)
            for i, rand in enumerate(randomizations, start=1):
                results.append(
                    run_episode(
                        model, name, condition, i, rand,
                        args.random_friction,
                        args.post_failure_kick,
                        control_dt,
                    )
                )
                if i % 10 == 0 or i == len(randomizations):
                    print(f"{i}/{len(randomizations)}", end=" ", flush=True)
            print()

    summary = aggregate(results)
    write_csv(out / "raw_episode_metrics.csv", [asdict(r) for r in results])
    write_csv(out / "summary_by_condition.csv", summary)

    config = {
        "baseline_model": args.baseline,
        "fault_tolerant_model": args.fault,
        "episodes_per_condition": args.episodes,
        "master_seed": args.seed,
        "command_velocity_mps": COMMAND_VELOCITY,
        "max_steps": MAX_STEPS,
        "failure_step": FAILURE_STEP,
        "physics_timestep_s": physics_dt,
        "control_timestep_s": control_dt,
        "random_initial": not args.no_random_initial,
        "random_friction": args.random_friction,
        "post_failure_kick": args.post_failure_kick,
        "initial_x_y_range_m": [X_RANGE, Y_RANGE],
        "initial_joint_position_std_rad": JOINT_POS_STD,
        "initial_linear_velocity_std_mps": LINEAR_VEL_STD,
        "initial_angular_velocity_std_rads": ANGULAR_VEL_STD,
        "initial_joint_velocity_std_rads": JOINT_VEL_STD,
    }
    (out / "evaluation_config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    (out / "evaluation_config.txt").write_text("\n".join(f"{k}: {v}" for k, v in config.items()) + "\n", encoding="utf-8")

    print_summary(summary)
    print("\nSaved:")
    print(out / "raw_episode_metrics.csv")
    print(out / "summary_by_condition.csv")
    print(out / "evaluation_config.json")
    print(out / "evaluation_config.txt")


if __name__ == "__main__":
    main()
