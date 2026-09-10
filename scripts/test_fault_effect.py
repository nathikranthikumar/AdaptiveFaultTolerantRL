import numpy as np

from environments.quadruped_env import QuadrupedEnv


LEGS = {
    "FL": [0, 1, 2],
    "FR": [3, 4, 5],
    "HL": [6, 7, 8],
    "HR": [9, 10, 11],
}


def run_scenario(name, failed_leg=None):

    print("\n" + "=" * 70)
    print(f"SCENARIO: {name}")
    print("=" * 70)

    env = QuadrupedEnv(
        randomize_faults=False
    )

    env.command_manager.set_fixed_command(0.5)

    env.reset()

    if failed_leg is not None:

        env.set_leg_fault(
            fault_type="leg_dead",
            leg_joints=failed_leg,
            severity=1.0,
        )

    # ---------------------------------------------------------
    # Deliberately NON-HOME policy action
    # ---------------------------------------------------------

    policy_action = np.array([
         0.4, -0.5,  0.6,
        -0.3,  0.7, -0.4,
         0.5, -0.6,  0.3,
        -0.4,  0.6, -0.5,
    ], dtype=np.float32)

    processed = env.action_manager.process_action(
        policy_action
    )

    faulted = env.fault_injector.apply(
        processed
    )

    print("\nProcessed action:")
    print(np.round(processed, 4))

    print("\nFaulted action:")
    print(np.round(faulted, 4))

    # ---------------------------------------------------------
    # Verify fault effect
    # ---------------------------------------------------------

    if failed_leg is not None:

        home = np.array([
            0.0, 1.04, -1.80,
            0.0, 1.04, -1.80,
            0.0, 1.04, -1.80,
            0.0, 1.04, -1.80,
        ], dtype=np.float32)

        print("\nAffected joints:")

        for j in failed_leg:

            print(
                f"joint {j}: "
                f"before={processed[j]:.4f}, "
                f"after={faulted[j]:.4f}, "
                f"home={home[j]:.4f}"
            )

    # ---------------------------------------------------------
    # Simulate
    # ---------------------------------------------------------

    initial_x = float(
        env.robot.data.qpos[0]
    )

    initial_height = float(
        env.robot.data.qpos[2]
    )

    max_steps = 500

    for step in range(max_steps):

        obs, reward, terminated, truncated, info = env.step(
            policy_action
        )

        if step % 50 == 0:

            x = float(
                env.robot.data.qpos[0]
            )

            height = float(
                env.robot.data.qpos[2]
            )

            print(
                f"step={step:3d} "
                f"x={x:.4f} "
                f"height={height:.4f} "
                f"reward={reward:.4f}"
            )

        if terminated or truncated:
            break

    final_x = float(
        env.robot.data.qpos[0]
    )

    final_height = float(
        env.robot.data.qpos[2]
    )

    print("\nRESULT")

    print(
        f"Distance : {final_x - initial_x:.4f}"
    )

    print(
        f"Height change : "
        f"{final_height - initial_height:.4f}"
    )

    print(
        f"Steps : {step + 1}"
    )

    env.close()

    return final_x - initial_x


if __name__ == "__main__":

    results = {}

    # ---------------------------------------------------------
    # Healthy
    # ---------------------------------------------------------

    results["Healthy"] = run_scenario(
        "Healthy",
        None
    )

    # ---------------------------------------------------------
    # Four complete-leg failures
    # ---------------------------------------------------------

    for name, joints in LEGS.items():

        results[name + "_dead"] = run_scenario(
            name + " LEG DEAD",
            joints
        )

    # ---------------------------------------------------------
    # Summary
    # ---------------------------------------------------------

    print("\n")
    print("=" * 70)
    print("SUMMARY")
    print("=" * 70)

    for name, distance in results.items():

        print(
            f"{name:15s} "
            f"distance = {distance:.4f} m"
        )
