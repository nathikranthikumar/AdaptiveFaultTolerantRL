import numpy as np

from environments.quadruped_env import QuadrupedEnv


LEGS = {
    "front_left": [0, 1, 2],
    "front_right": [3, 4, 5],
    "rear_left": [6, 7, 8],
    "rear_right": [9, 10, 11],
}


def print_actuator_status(env, affected_joints):

    gains = env.robot.model.actuator_gainprm[:, 0]

    print("\nActuator gain status:")
    for i, gain in enumerate(gains):
        state = "DISABLED" if i in affected_joints else "ACTIVE"
        print(
            f"  actuator {i:2d}: "
            f"gain={gain:7.2f}  {state}"
        )

    affected_gains = gains[affected_joints]

    remaining_joints = [
        i for i in range(env.robot.model.nu)
        if i not in affected_joints
    ]

    remaining_gains = gains[remaining_joints]

    print("\nAffected actuator gains:")
    print(affected_gains)

    print("\nRemaining actuator gains:")
    print(remaining_gains)

    assert np.allclose(
        affected_gains,
        0.0
    ), "ERROR: affected actuators are not disabled!"

    assert np.all(
        remaining_gains > 0.0
    ), "ERROR: one or more healthy actuators are disabled!"

    print("\nPASS: physical actuator configuration is correct.")


def run_motion_test(env, steps=100):

    print("\nMotion test:")

    velocities = []

    for step in range(steps):

        action = np.zeros(
            12,
            dtype=np.float32
        )

        observation, reward, terminated, truncated, info = (
            env.step(action)
        )

        vx = float(
            env.robot.get_base_body_velocity()[0]
        )

        height = float(
            env.robot.data.qpos[2]
        )

        velocities.append(vx)

        if step % 20 == 0:

            print(
                f"step={step:3d} "
                f"height={height:.3f} "
                f"vx={vx:.4f} "
                f"reward={reward:.4f}"
            )

        if terminated or truncated:
            print(
                f"Episode ended at step {step}"
            )
            break

    print(
        "\nMean vx during diagnostic:",
        f"{np.mean(velocities):.4f} m/s"
    )


def main():

    print("=" * 70)
    print("COMPLETE LEG FAILURE DIAGNOSTIC")
    print("=" * 70)

    for leg_name, joints in LEGS.items():

        print("\n" + "=" * 70)
        print(f"TESTING: {leg_name.upper()}")
        print(f"Failed actuators: {joints}")
        print("=" * 70)

        env = QuadrupedEnv(
            randomize_faults=False
        )

        env.command_manager.set_fixed_command(0.20)

        env.reset()

        print("\nHealthy actuator gains before failure:")
        print(
            env.robot.model.actuator_gainprm[:, 0]
        )

        env.set_leg_fault(
            fault_type="leg_dead",
            leg_joints=joints,
            severity=1.0,
        )

        # Apply the same physical-fault configuration
        # used by QuadrupedEnv.step().
        env.robot.restore_all_actuators()

        env.robot.disable_actuators(
            joints
        )

        print_actuator_status(
            env,
            joints
        )

        run_motion_test(
            env,
            steps=100
        )

        env.close()

    print("\n" + "=" * 70)
    print("LEG FAILURE DIAGNOSTIC COMPLETE")
    print("=" * 70)


if __name__ == "__main__":
    main()
