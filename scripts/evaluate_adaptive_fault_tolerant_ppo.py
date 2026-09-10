import numpy as np
from stable_baselines3 import PPO

import os
import sys

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from environments.quadruped_env import QuadrupedEnv


MODEL_PATH = (
    "results/adaptive_fault_tolerant_v15/"
    "seed_0/models/""adaptive_fault_tolerant_v15_seed_0"
)

NUM_EPISODES = 10
MAX_STEPS = 1000
FAILURE_STEP = 250
COMMAND_VELOCITY = 0.20


CONDITIONS = {
    "HEALTHY": None,
    "FRONT_LEFT": 0,
    "FRONT_RIGHT": 1,
    "REAR_LEFT": 2,
    "REAR_RIGHT": 3,
}


def evaluate_condition(name, forced_leg):

    print("\n" + "=" * 75)
    print(f"CONDITION: {name}")
    print("=" * 75)

    env = QuadrupedEnv(
        randomize_faults=False
    )

    env.command_manager.set_fixed_command(
        COMMAND_VELOCITY
    )

    model = PPO.load(
        MODEL_PATH,
        device="cpu"
    )

    results = []

    for episode in range(NUM_EPISODES):

        obs, info = env.reset()
        failure_announced = False
        # ---------------------------------------------------------
        # Controlled evaluation: fixed failure time
        # ---------------------------------------------------------

        env.failure_trigger_step = FAILURE_STEP
        env.forced_failure_leg = forced_leg

        if forced_leg is None:

            env.enable_mid_episode_fault = False
            env.forced_failure_leg = None
            env.set_fault(
                fault_type="none"
            )
            env.failure_triggered = False
            env.failure_leg = None

        else:

            env.enable_mid_episode_fault = True
            env.failure_triggered = False
            env.failure_leg = None

            print(
                f"Episode {episode + 1}: "
                f"mode={'HEALTHY' if forced_leg is None else env.leg_names[forced_leg]} "
                f"trigger={FAILURE_STEP} "
                #f"fault={env.fault_injector.fault_type}"
            )
            fault_active = bool(
                info.get("fault_active", env.failure_triggered)
            )
            if fault_active and not failure_announced:
                print(
                    f"[FAULT INJECTED] "
                    f"Leg={info.get('failure_leg',  env.failure_leg)} "
                    f"at step={env.episode_step}"
                )
                failure_announced = True

        pre_distance = 0.0
        post_distance = 0.0

        pre_velocity = []
        post_velocity = []

        terminated = False
        truncated = False

        for step in range(MAX_STEPS):

            action, _ = model.predict(
                obs,
                deterministic=True
            )

            obs, reward, terminated, truncated, info = (
                env.step(action)
            )

            vx = float(
                env.robot.get_base_body_velocity()[0]
            )

            dt = env.robot.model.opt.timestep

            if step < FAILURE_STEP:
                pre_distance += vx * dt
                pre_velocity.append(vx)
            else:
                post_distance += vx * dt
                post_velocity.append(vx)

            if terminated or truncated:
                break

        episode_length = step + 1

        failed = bool(
            terminated and not truncated
        )

        pre_mean_velocity = (
            float(np.mean(pre_velocity))
            if pre_velocity else 0.0
        )

        post_mean_velocity = (
            float(np.mean(post_velocity))
            if post_velocity else 0.0
        )

        post_survival_steps = max(
            episode_length - FAILURE_STEP,
            0
        )

        results.append({
            "length": episode_length,
            "failed": failed,
            "pre_distance": pre_distance,
            "post_distance": post_distance,
            "pre_velocity": pre_mean_velocity,
            "post_velocity": post_mean_velocity,
            "post_survival_steps": post_survival_steps,
        })

        print(
            f"Episode {episode + 1:2d}: "
            f"length={episode_length:4d} "
            f"pre_v={pre_mean_velocity:6.3f} "
            f"post_v={post_mean_velocity:6.3f} "
            f"post_dist={post_distance:7.3f} m "
            f"post_survival={post_survival_steps:4d} "
            f"fall={failed}"
        )

    fall_rate = 100.0 * np.mean([
        r["failed"] for r in results
    ])

    survival_rate = 100.0 - fall_rate

    mean_length = np.mean([
        r["length"] for r in results
    ])

    mean_pre_velocity = np.mean([
        r["pre_velocity"] for r in results
    ])

    mean_post_velocity = np.mean([
        r["post_velocity"] for r in results
    ])

    mean_post_distance = np.mean([
        r["post_distance"] for r in results
    ])

    mean_post_survival = np.mean([
        r["post_survival_steps"] for r in results
    ])

    print("\n" + "-" * 75)
    print(f"{name} SUMMARY")
    print("-" * 75)

    print(
        f"Mean episode length      : {mean_length:.1f}"
    )

    print(
        f"Mean pre-failure velocity: "
        f"{mean_pre_velocity:.3f} m/s"
    )

    print(
        f"Mean post-failure velocity: "
        f"{mean_post_velocity:.3f} m/s"
    )

    print(
        f"Mean post-failure distance: "
        f"{mean_post_distance:.3f} m"
    )

    print(
        f"Mean post-failure survival: "
        f"{mean_post_survival:.1f} steps"
    )

    print(
        f"Fall rate                 : {fall_rate:.1f}%"
    )

    print(
        f"Survival rate             : {survival_rate:.1f}%"
    )

    return {
        "condition": name,
        "mean_length": mean_length,
        "pre_velocity": mean_pre_velocity,
        "post_velocity": mean_post_velocity,
        "post_distance": mean_post_distance,
        "post_survival": mean_post_survival,
        "fall_rate": fall_rate,
        "survival_rate": survival_rate,
    }


if __name__ == "__main__":

    print("=" * 75)
    print("ADAPTIVE FAULT-TOLERANT PPO EVALUATION")
    print("=" * 75)

    print("Model:")
    print(MODEL_PATH)

    print(
        f"\nFailure trigger: "
        f"{FAILURE_STEP} steps "
        f"({FAILURE_STEP * 0.002:.3f} s)"
    )

    all_results = []

    for name, forced_leg in CONDITIONS.items():

        result = evaluate_condition(
            name,
            forced_leg
        )

        all_results.append(result)

    print("\n\n" + "=" * 95)
    print("FINAL ADAPTIVE FAULT-TOLERANT RESULTS")
    print("=" * 95)

    print(
        f"{'Condition':<18}"
        f"{'Length':>10}"
        f"{'Pre-V':>12}"
        f"{'Post-V':>12}"
        f"{'Post-D':>12}"
        f"{'Post-Surv':>12}"
        f"{'Fall %':>10}"
    )

    print("-" * 95)

    for r in all_results:

        print(
            f"{r['condition']:<18}"
            f"{r['mean_length']:>10.1f}"
            f"{r['pre_velocity']:>12.3f}"
            f"{r['post_velocity']:>12.3f}"
            f"{r['post_distance']:>12.3f}"
            f"{r['post_survival']:>12.1f}"
            f"{r['fall_rate']:>10.1f}"
        )

    print("=" * 95)
