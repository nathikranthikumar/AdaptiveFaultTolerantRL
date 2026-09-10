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
    "results/adaptive_fault_tolerant_v12/"
    "seed_0/models/adaptive_fault_tolerant_v12_seed_0.zip"
)

FAILURE_STEP = 250
START_LOG_STEP = 245
END_LOG_STEP = 350
MAX_STEPS = 360

LEGS = {
    "FRONT_LEFT": 0,
    "FRONT_RIGHT": 1,
}


def get_roll_pitch(env):
    """Return body roll and pitch in degrees."""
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


def run_case(model, leg_name, forced_leg_index):

    print()
    print("=" * 145)
    print(f"V12 TRANSITION DIAGNOSTIC: {leg_name}")
    print("=" * 145)

    env = QuadrupedEnv(randomize_faults=False)

    # Reset first. reset() otherwise overwrites the failure settings.
    obs, _ = env.reset()

    env.failure_trigger_step = FAILURE_STEP
    env.forced_failure_leg = forced_leg_index
    env.enable_mid_episode_fault = True

    print(
        f"Model        : {MODEL_PATH}\n"
        f"Failed leg   : {leg_name}\n"
        f"Failure step : {FAILURE_STEP}\n"
        f"Log range    : {START_LOG_STEP}-{END_LOG_STEP}"
    )

    print()
    print(
        f"{'STEP':>5} "
        f"{'FAULT':>10} "
        f"{'HEIGHT':>8} "
        f"{'ROLL':>8} "
        f"{'PITCH':>8} "
        f"{'VX':>9} "
        f"{'A_NORM':>9} "
        f"{'FR':>22} "
        f"{'RL':>22} "
        f"{'RR':>22}"
    )

    print("-" * 145)

    rows = []

    for step in range(1, MAX_STEPS + 1):

        action, _ = model.predict(
            obs,
            deterministic=True,
        )

        action = np.asarray(
            action,
            dtype=np.float32,
        ).reshape(-1)

        obs, reward, terminated, truncated, _ = env.step(action)

        height = float(env.robot.data.qpos[2])
        roll, pitch = get_roll_pitch(env)

        body_velocity = env.robot.get_base_body_velocity()
        vx = float(body_velocity[0])

        action_norm = float(np.linalg.norm(action))

        fault_type = str(
            getattr(
                env.fault_injector,
                "fault_type",
                "unknown",
            )
        )

        row = {
            "step": step,
            "fault": fault_type,
            "height": height,
            "roll": roll,
            "pitch": pitch,
            "vx": vx,
            "action_norm": action_norm,
            "fr": action[3:6].copy(),
            "rl": action[6:9].copy(),
            "rr": action[9:12].copy(),
        }

        rows.append(row)

        if START_LOG_STEP <= step <= END_LOG_STEP:

            marker = ""

            if step == FAILURE_STEP:
                marker = " <--- FAILURE"

            print(
                f"{step:5d} "
                f"{fault_type:>10} "
                f"{height:8.4f} "
                f"{roll:8.2f} "
                f"{pitch:8.2f} "
                f"{vx:9.4f} "
                f"{action_norm:9.4f} "
                f"{str(np.round(action[3:6], 3)):>22} "
                f"{str(np.round(action[6:9], 3)):>22} "
                f"{str(np.round(action[9:12], 3)):>22}"
                f"{marker}"
            )

        if terminated or truncated:

            print()
            print(
                f"[TERMINATED/TRUNCATED] "
                f"step={step}, "
                f"height={height:.4f}, "
                f"roll={roll:.2f}°, "
                f"pitch={pitch:.2f}°, "
                f"vx={vx:.4f}"
            )

            break

    # -------------------------------------------------------------
    # Summary over the last 50 logged steps
    # -------------------------------------------------------------
    stable_rows = [
        r for r in rows
        if max(START_LOG_STEP + 50, FAILURE_STEP + 50)
        <= r["step"]
        <= END_LOG_STEP
    ]

    print()
    print("-" * 80)
    print(f"{leg_name} STEADY-STATE SUMMARY")
    print("-" * 80)

    if stable_rows:
        mean_height = np.mean(
            [r["height"] for r in stable_rows]
        )

        mean_roll = np.mean(
            [r["roll"] for r in stable_rows]
        )

        mean_pitch = np.mean(
            [r["pitch"] for r in stable_rows]
        )

        mean_vx = np.mean(
            [r["vx"] for r in stable_rows]
        )

        mean_action_norm = np.mean(
            [r["action_norm"] for r in stable_rows]
        )

        print(f"Mean height          : {mean_height:.4f} m")
        print(f"Mean roll            : {mean_roll:.2f}°")
        print(f"Mean pitch           : {mean_pitch:.2f}°")
        print(f"Mean forward velocity: {mean_vx:.4f} m/s")
        print(f"Mean action norm     : {mean_action_norm:.4f}")

    else:
        print("No steady-state rows available.")

    print("-" * 80)

    del env

    return rows


def main():

    print("=" * 145)
    print("V12 FRONT-LEG FAILURE COMPARISON")
    print("=" * 145)
    print(f"Model: {MODEL_PATH}")

    print("\nLoading V12 model...")
    model = PPO.load(
        MODEL_PATH,
        device="cpu",
    )

    all_results = {}

    for leg_name, leg_index in LEGS.items():

        all_results[leg_name] = run_case(
            model,
            leg_name,
            leg_index,
        )

    print()
    print("=" * 100)
    print("FINAL FRONT-LEG COMPARISON")
    print("=" * 100)

    for leg_name in LEGS:

        rows = all_results[leg_name]

        steady_rows = [
            r for r in rows
            if r["step"] >= FAILURE_STEP + 50
            and r["step"] <= END_LOG_STEP
        ]

        if not steady_rows:
            continue

        mean_vx = np.mean(
            [r["vx"] for r in steady_rows]
        )

        mean_height = np.mean(
            [r["height"] for r in steady_rows]
        )

        mean_abs_roll = np.mean(
            [abs(r["roll"]) for r in steady_rows]
        )

        mean_abs_pitch = np.mean(
            [abs(r["pitch"]) for r in steady_rows]
        )

        print(
            f"{leg_name:12s} "
            f"mean_vx={mean_vx: .4f} m/s, "
            f"height={mean_height:.4f} m, "
            f"|roll|={mean_abs_roll:.2f}°, "
            f"|pitch|={mean_abs_pitch:.2f}°"
        )

    print("=" * 100)


if __name__ == "__main__":
    main()
