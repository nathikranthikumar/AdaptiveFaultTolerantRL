import numpy as np

from environments.quadruped_env import QuadrupedEnv


LEGS = {
    "FL": [0, 1, 2],
    "FR": [3, 4, 5],
    "HL": [6, 7, 8],
    "HR": [9, 10, 11],
}


def get_gain_state(env):
    return np.array(
        [
            env.robot.model.actuator_gainprm[i, 0]
            for i in range(12)
        ],
        dtype=np.float32,
    )


def print_state(env, name):

    print("\n" + "=" * 70)
    print(name)
    print("=" * 70)

    gains = get_gain_state(env)

    for i, gain in enumerate(gains):
        print(f"{i:2d}: gain={gain:7.1f}")


env = QuadrupedEnv(randomize_faults=False)

for leg_name, joints in LEGS.items():

    print("\n")
    print("#" * 70)
    print(f"TESTING {leg_name} COMPLETE LEG FAILURE")
    print("#" * 70)

    # ---------------------------------------------------------
    # Reset
    # ---------------------------------------------------------

    env.reset()

    healthy_gains = get_gain_state(env)

    assert np.allclose(
        healthy_gains,
        500.0
    ), f"Reset failed before {leg_name} test"

    # ---------------------------------------------------------
    # Configure fault
    # ---------------------------------------------------------

    env.set_leg_fault(
        fault_type="leg_dead",
        leg_joints=joints,
        severity=1.0,
    )

    env.robot.disable_actuators(joints)

    print_state(
        env,
        f"{leg_name} DEAD"
    )

    # ---------------------------------------------------------
    # Verify dead actuators
    # ---------------------------------------------------------

    gains = get_gain_state(env)

    for joint in joints:

        assert gains[joint] == 0.0, (
            f"{leg_name}: actuator {joint} "
            f"was not disabled"
        )

    # ---------------------------------------------------------
    # Verify remaining actuators
    # ---------------------------------------------------------

    healthy_joints = [
        i for i in range(12)
        if i not in joints
    ]

    for joint in healthy_joints:

        assert gains[joint] == 500.0, (
            f"{leg_name}: healthy actuator {joint} "
            f"was incorrectly disabled"
        )

    print(f"\n✓ {leg_name}: correct actuators disabled")
    print("✓ Remaining actuators remain active")

    # ---------------------------------------------------------
    # Run short simulation
    # ---------------------------------------------------------

    action = np.zeros(
        12,
        dtype=np.float32
    )

    print("\nRunning simulation...")

    for step in range(50):

        obs, reward, terminated, truncated, info = env.step(
            action
        )

        if step % 10 == 0:

            height = env.robot.data.qpos[2]

            print(
                f"step={step:3d} "
                f"height={height:.3f}"
            )

        if terminated or truncated:

            print(
                f"Episode terminated at step {step}"
            )

            break

    # ---------------------------------------------------------
    # Verify fault persists
    # ---------------------------------------------------------

    gains_after = get_gain_state(env)

    for joint in joints:

        assert gains_after[joint] == 0.0, (
            f"{leg_name}: actuator {joint} "
            f"was restored unexpectedly"
        )

    print(
        f"✓ {leg_name}: fault persisted during simulation"
    )

    # ---------------------------------------------------------
    # Reset
    # ---------------------------------------------------------

    env.reset()

    reset_gains = get_gain_state(env)

    assert np.allclose(
        reset_gains,
        500.0
    ), f"{leg_name}: reset did not restore actuators"

    print(
        f"✓ {leg_name}: reset restored all actuators"
    )


print("\n")
print("=" * 70)
print("ALL FOUR LEG FAILURE TESTS PASSED")
print("=" * 70)
