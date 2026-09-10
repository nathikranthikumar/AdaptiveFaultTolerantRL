import os
import sys
import numpy as np

# ---------------------------------------------------------------------
# Add project root so the script can be run directly:
# python scripts/search_three_leg_posture.py
# ---------------------------------------------------------------------
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from environments.quadruped_env import QuadrupedEnv


# ---------------------------------------------------------------------
# Spot HOME posture
# ---------------------------------------------------------------------
HOME = np.array([
    0.0, 1.04, -1.80,   # FRONT_LEFT
    0.0, 1.04, -1.80,   # FRONT_RIGHT
    0.0, 1.04, -1.80,   # REAR_LEFT
    0.0, 1.04, -1.80,   # REAR_RIGHT
], dtype=np.float32)


LEG_NAMES = [
    "FRONT_LEFT",
    "FRONT_RIGHT",
    "REAR_LEFT",
    "REAR_RIGHT",
]

LEG_JOINTS = {
    "FRONT_LEFT": [0, 1, 2],
    "FRONT_RIGHT": [3, 4, 5],
    "REAR_LEFT": [6, 7, 8],
    "REAR_RIGHT": [9, 10, 11],
}


# Search ranges in radians around HOME.
# hx = hip ab/ad, hy = hip pitch, kn = knee.
JOINT_RANGES = np.array([
    [-0.25, 0.25],   # hx
    [-0.25, 0.25],   # hy
    [-0.40, 0.40],   # knee
], dtype=np.float32)


N_CANDIDATES = 40
TEST_STEPS = 150
SEED = 42

def get_roll_pitch(env):
    """Return body roll and pitch in degrees directly from MuJoCo."""
    rotation_matrix = env.robot.data.xmat[1].reshape(3, 3)

    # Same convention used for the robot orientation diagnostics.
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


def evaluate_candidate(env, failed_leg, joint_offsets):
    """
    Apply a complete-leg failure at the beginning of the episode and
    hold the candidate three-leg posture for TEST_STEPS.
    """

    # Reset first because reset() overwrites failure configuration.
    env.reset()

    # Force failure immediately after the first step.
    env.failure_trigger_step = 1
    env.forced_failure_leg = LEG_NAMES.index(failed_leg)
    env.enable_mid_episode_fault = True

    # Convert desired joint offsets to policy action.
    action_scale = float(env.action_manager.action_scale)

    action = np.zeros(12, dtype=np.float32)

    for leg_name, joint_ids in LEG_JOINTS.items():
        if leg_name == failed_leg:
            continue

        for local_idx, joint_id in enumerate(joint_ids):
            offset = float(joint_offsets[joint_id])

            if action_scale <= 0.0:
                raise RuntimeError(
                    f"Invalid action_scale={action_scale}"
                )

            action[joint_id] = offset / action_scale

    action = np.clip(action, -1.0, 1.0)

    max_abs_roll = 0.0
    max_abs_pitch = 0.0
    min_height = float("inf")
    alive_steps = 0
    terminated = False

    for step in range(TEST_STEPS):
        _, _, terminated, truncated, _ = env.step(action)

        roll, pitch = get_roll_pitch(env)
        height = float(env.robot.data.qpos[2])

        max_abs_roll = max(max_abs_roll, abs(roll))
        max_abs_pitch = max(max_abs_pitch, abs(pitch))
        min_height = min(min_height, height)

        alive_steps += 1

        if terminated or truncated:
            break

    # Smaller score is better.
    #
    # Main priority:
    #   1. survival
    #   2. reasonable roll/pitch
    #   3. sufficient height
    survival_loss = float(TEST_STEPS - alive_steps)

    stability_loss = (
        max_abs_roll
        + max_abs_pitch
    )

    height_loss = max(0.0, 0.25 - min_height) * 100.0

    score = (
        survival_loss * 1000.0
        + stability_loss
        + height_loss
    )

    return {
        "score": score,
        "alive_steps": alive_steps,
        "max_abs_roll": max_abs_roll,
        "max_abs_pitch": max_abs_pitch,
        "min_height": min_height,
        "terminated": terminated,
        "action": action.copy(),
        "offsets": joint_offsets.copy(),
    }


def random_candidate(rng, failed_leg):
    """
    Generate a compensatory posture.

    The failed leg remains at HOME because its actuators are disabled.
    The remaining three legs receive random joint offsets.
    """

    offsets = np.zeros(12, dtype=np.float32)

    failed_joints = set(LEG_JOINTS[failed_leg])

    for joint_id in range(12):
        if joint_id in failed_joints:
            offsets[joint_id] = 0.0
            continue

        joint_type = joint_id % 3

        low, high = JOINT_RANGES[joint_type]

        offsets[joint_id] = rng.uniform(low, high)

    return offsets


def print_candidate(rank, result, failed_leg):
    print(
        f"{rank:2d}. "
        f"{failed_leg:11s} "
        f"score={result['score']:9.2f} "
        f"alive={result['alive_steps']:3d}/{TEST_STEPS} "
        f"max_roll={result['max_abs_roll']:6.2f}° "
        f"max_pitch={result['max_abs_pitch']:6.2f}° "
        f"min_h={result['min_height']:.3f}"
    )


def search_leg(env, failed_leg, rng):
    print()
    print("=" * 78)
    print(f"SEARCHING COMPENSATORY POSTURES: {failed_leg}")
    print("=" * 78)

    results = []

    for candidate_idx in range(1, N_CANDIDATES + 1):
        offsets = random_candidate(rng, failed_leg)

        try:
            result = evaluate_candidate(
                env,
                failed_leg,
                offsets,
            )
            results.append(result)

        except Exception as exc:
            print(
                f"Candidate {candidate_idx} failed with error: {exc}"
            )
            continue

    if not results:
        print("No valid candidates were evaluated.")
        return None

    results.sort(key=lambda x: x["score"])

    print()
    print("TOP CANDIDATES")
    print("-" * 78)

    for rank, result in enumerate(results[:5], start=1):
        print_candidate(rank, result, failed_leg)

    best = results[0]

    print()
    print("BEST POSTURE")
    print("-" * 78)

    print(f"Failed leg       : {failed_leg}")
    print(f"Alive steps      : {best['alive_steps']}/{TEST_STEPS}")
    print(f"Maximum |roll|   : {best['max_abs_roll']:.2f} deg")
    print(f"Maximum |pitch|  : {best['max_abs_pitch']:.2f} deg")
    print(f"Minimum height   : {best['min_height']:.3f} m")
    print(f"Score            : {best['score']:.2f}")

    print()
    print("Joint offsets from HOME")
    print("-" * 78)

    for leg_name, joint_ids in LEG_JOINTS.items():
        values = best["offsets"][joint_ids]

        print(
            f"{leg_name:11s}: "
            f"hx={values[0]: .4f}, "
            f"hy={values[1]: .4f}, "
            f"kn={values[2]: .4f}"
        )

    return best


def main():
    print("=" * 78)
    print("THREE-LEG COMPENSATORY POSTURE SEARCH")
    print("=" * 78)
    print(f"Candidates per leg : {N_CANDIDATES}")
    print(f"Test steps         : {TEST_STEPS}")
    print(f"Random seed        : {SEED}")
    print()

    rng = np.random.default_rng(SEED)

    env = QuadrupedEnv(randomize_faults=False)

    all_best = {}

    try:
        # We are primarily interested in front-leg failure because
        # the previous HOME-posture experiment failed there.
        search_order = [
            "FRONT_LEFT",
            "FRONT_RIGHT",
            "REAR_LEFT",
            "REAR_RIGHT",
        ]

        for failed_leg in search_order:
            best = search_leg(
                env,
                failed_leg,
                rng,
            )

            if best is not None:
                all_best[failed_leg] = best

        print()
        print("=" * 78)
        print("FINAL SUMMARY")
        print("=" * 78)

        for failed_leg in search_order:
            if failed_leg not in all_best:
                continue

            result = all_best[failed_leg]

            feasible = (
                result["alive_steps"] == TEST_STEPS
                and result["max_abs_roll"] < 20.0
                and result["max_abs_pitch"] < 20.0
                and result["min_height"] > 0.25
            )

            status = "FEASIBLE" if feasible else "NOT YET FEASIBLE"

            print(
                f"{failed_leg:11s}: "
                f"{status:17s} "
                f"alive={result['alive_steps']:3d}/{TEST_STEPS}, "
                f"roll={result['max_abs_roll']:.2f}°, "
                f"pitch={result['max_abs_pitch']:.2f}°, "
                f"height={result['min_height']:.3f} m"
            )

        print()
        print("Interpretation:")
        print(
            "A FEASIBLE result means the simulator appears to provide "
            "enough control authority for a stable three-leg posture."
        )
        print(
            "If FRONT_LEFT/FRONT_RIGHT remain infeasible, we should "
            "inspect the physical/control formulation before V4 training."
        )

    finally:
        # QuadrupedEnv currently has no close() requirement.
        del env


if __name__ == "__main__":
    main()
