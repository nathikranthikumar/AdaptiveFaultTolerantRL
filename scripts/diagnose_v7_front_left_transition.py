import os
import sys
import numpy as np

# ---------------------------------------------------------------------
# Project root
# ---------------------------------------------------------------------
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from stable_baselines3 import PPO
from environments.quadruped_env import QuadrupedEnv


# ---------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------
MODEL_PATH = (
    "results/adaptive_fault_tolerant_v7/"
    "seed_0/models/"
    "adaptive_fault_tolerant_v7_seed_0.zip"
)

FAILED_LEG = 0                 # FRONT_LEFT
FAILURE_STEP = 250
START_LOG_STEP = 240
END_LOG_STEP = 300
MAX_STEPS = 320


def print_header():
    print("=" * 120)
    print("V7 FRONT_LEFT FAILURE TRANSITION DIAGNOSTIC")
    print("=" * 120)
    print(f"Model          : {MODEL_PATH}")
    print(f"Failed leg     : FRONT_LEFT")
    print(f"Failure step   : {FAILURE_STEP}")
    print(f"Logging steps  : {START_LOG_STEP}-{END_LOG_STEP}")
    print("=" * 120)


def main():
    print_header()

    # -------------------------------------------------------------
    # Environment
    # -------------------------------------------------------------
    env = QuadrupedEnv(randomize_faults=False)

    # -------------------------------------------------------------
    # Load V7
    # -------------------------------------------------------------
    print("\nLoading V7 model...")
    model = PPO.load(
        MODEL_PATH,
        device="cpu",
    )

    # -------------------------------------------------------------
    # Reset FIRST
    # Then configure the forced failure.
    # -------------------------------------------------------------
    obs, info = env.reset()

    env.failure_trigger_step = FAILURE_STEP
    env.forced_failure_leg = FAILED_LEG
    env.enable_mid_episode_fault = True

    print("Environment configured.")
    print()

    # -------------------------------------------------------------
    # Header
    # -------------------------------------------------------------
    print(
        f"{'STEP':>5} "
        f"{'FAULT':>10} "
        f"{'LEG':>12} "
        f"{'HEIGHT':>9} "
        f"{'ROLL':>9} "
        f"{'PITCH':>9} "
        f"{'VX':>9} "
        f"{'A_NORM':>10} "
        f"{'A_FL':>24} "
        f"{'A_FR':>24} "
        f"{'A_RL':>24} "
        f"{'A_RR':>24}"
    )

    print("-" * 160)

    previous_fault = None
    previous_leg = None

    # -------------------------------------------------------------
    # Roll/pitch calculation directly from MuJoCo
    # -------------------------------------------------------------
    def get_roll_pitch():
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

    # -------------------------------------------------------------
    # Main simulation
    # -------------------------------------------------------------
    for step in range(1, MAX_STEPS + 1):

        # deterministic policy inference
        action, _ = model.predict(
            obs,
            deterministic=True,
        )

        # Make sure action is a flat float32 vector.
        action = np.asarray(
            action,
            dtype=np.float32,
        ).reshape(-1)

        obs, reward, terminated, truncated, info = env.step(action)

        # Current robot state
        height = float(env.robot.data.qpos[2])

        roll, pitch = get_roll_pitch()

        body_velocity = env.robot.get_base_body_velocity()
        vx = float(body_velocity[0])

        action_norm = float(np.linalg.norm(action))

        current_fault = getattr(
            env.fault_injector,
            "fault_type",
            "unknown",
        )

        current_leg = getattr(
            env,
            "failure_leg",
            None,
        )

        # ---------------------------------------------------------
        # Print every step during transition.
        # Also print the exact trigger step.
        # ---------------------------------------------------------
        if START_LOG_STEP <= step <= END_LOG_STEP:

            fault_changed = (
                current_fault != previous_fault
                or current_leg != previous_leg
            )

            trigger_marker = " <--- FAILURE TRIGGER" if step == FAILURE_STEP else ""

            if fault_changed or step in (
                START_LOG_STEP,
                FAILURE_STEP - 1,
                FAILURE_STEP,
                FAILURE_STEP + 1,
                END_LOG_STEP,
            ):
                trigger_marker += "  [STATE CHANGE]"

            print(
                f"{step:5d} "
                f"{str(current_fault):>10} "
                f"{str(current_leg):>12} "
                f"{height:9.4f} "
                f"{roll:9.2f} "
                f"{pitch:9.2f} "
                f"{vx:9.4f} "
                f"{action_norm:10.4f} "
                f"{str(np.round(action[0:3], 3)):>24} "
                f"{str(np.round(action[3:6], 3)):>24} "
                f"{str(np.round(action[6:9], 3)):>24} "
                f"{str(np.round(action[9:12], 3)):>24}"
                f"{trigger_marker}"
            )

        previous_fault = current_fault
        previous_leg = current_leg

        if terminated or truncated:
            print()
            print(
                f"[TERMINATED/TRUNCATED] step={step}, "
                f"fault={current_fault}, "
                f"leg={current_leg}, "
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
