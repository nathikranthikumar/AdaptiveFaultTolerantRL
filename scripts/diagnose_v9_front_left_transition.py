import os
import sys
import numpy as np

PROJECT_ROOT = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from stable_baselines3 import PPO
from environments.quadruped_env import QuadrupedEnv


MODEL_PATH = (
    "results/adaptive_fault_tolerant_v9/"
    "seed_0/models/"
    "adaptive_fault_tolerant_v9_seed_0.zip"
)

FAILED_LEG = 0  # FRONT_LEFT
FAILURE_STEP = 250

START_LOG_STEP = 245
END_LOG_STEP = 350
MAX_STEPS = 360


def get_roll_pitch(env):
    rotation_matrix = env.robot.data.xmat[1].reshape(3, 3)

    roll = np.arctan2(
        rotation_matrix[2, 1],
        rotation_matrix[2, 2],
    )

    pitch = np.arctan2(
        -rotation_matrix[2, 0],
        np.sqrt(
            rotation_matrix[2, 1] ** 2
            + rotation_matrix[2, 2] ** 2
        ),
    )

    return (
        float(np.degrees(roll)),
        float(np.degrees(pitch)),
    )


def main():

    print("=" * 120)
    print("V9 FRONT_LEFT POST-FAILURE BEHAVIOR DIAGNOSTIC")
    print("=" * 120)
    print(f"Model        : {MODEL_PATH}")
    print(f"Failure step : {FAILURE_STEP}")
    print(f"Log range    : {START_LOG_STEP}-{END_LOG_STEP}")
    print("=" * 120)

    env = QuadrupedEnv(randomize_faults=False)

    model = PPO.load(
        MODEL_PATH,
        device="cpu",
    )

    obs, _ = env.reset()

    # Configure only AFTER reset().
    env.failure_trigger_step = FAILURE_STEP
    env.forced_failure_leg = FAILED_LEG
    env.enable_mid_episode_fault = True

    print()
    print(
        f"{'STEP':>5} "
        f"{'FAULT':>10} "
        f"{'HEIGHT':>8} "
        f"{'ROLL':>8} "
        f"{'PITCH':>8} "
        f"{'VX':>9} "
        f"{'ACT_NORM':>9} "
        f"{'FL':>23} "
        f"{'FR':>23} "
        f"{'RL':>23} "
        f"{'RR':>23}"
    )

    print("-" * 150)

    for step in range(1, MAX_STEPS + 1):

        action, _ = model.predict(
            obs,
            deterministic=True,
        )

        action = np.asarray(
            action,
            dtype=np.float32,
        ).reshape(-1)

        obs, reward, terminated, truncated, _ = env.step(
            action
        )

        height = float(env.robot.data.qpos[2])
        roll, pitch = get_roll_pitch(env)

        body_velocity = env.robot.get_base_body_velocity()
        vx = float(body_velocity[0])

        action_norm = float(np.linalg.norm(action))

        if START_LOG_STEP <= step <= END_LOG_STEP:

            marker = ""

            if step == FAILURE_STEP:
                marker = " <--- FAILURE"

            print(
                f"{step:5d} "
                f"{str(env.fault_injector.fault_type):>10} "
                f"{height:8.4f} "
                f"{roll:8.2f} "
                f"{pitch:8.2f} "
                f"{vx:9.4f} "
                f"{action_norm:9.4f} "
                f"{str(np.round(action[0:3], 3)):>23} "
                f"{str(np.round(action[3:6], 3)):>23} "
                f"{str(np.round(action[6:9], 3)):>23} "
                f"{str(np.round(action[9:12], 3)):>23}"
                f"{marker}"
            )

        if terminated or truncated:

            print()
            print(
                f"TERMINATED/TRUNCATED at step {step}: "
                f"height={height:.4f}, "
                f"roll={roll:.2f}°, "
                f"pitch={pitch:.2f}°, "
                f"vx={vx:.4f}"
            )

            break

    print()
    print("=" * 120)
    print("DIAGNOSTIC COMPLETED")
    print("=" * 120)


if __name__ == "__main__":
    main()
