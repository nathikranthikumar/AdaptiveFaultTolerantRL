import numpy as np

from environments.quadruped_env import QuadrupedEnv


LEGS = {
    "FL": [0, 1, 2],
    "FR": [3, 4, 5],
    "HL": [6, 7, 8],
    "HR": [9, 10, 11],
}


def run_test(name, joints):

    print("\n" + "=" * 70)
    print(f"PHYSICAL TEST: {name}")
    print("=" * 70)

    env = QuadrupedEnv(
        randomize_faults=False
    )

    env.command_manager.set_fixed_command(0.5)

    obs, _ = env.reset()

    env.set_leg_fault(
        fault_type="leg_dead",
        leg_joints=joints,
        severity=1.0,
    )

    initial_x = float(
        env.robot.data.qpos[0]
    )

    max_steps = 500

    for step in range(max_steps):

        # Zero policy for now.
        action = np.zeros(
            12,
            dtype=np.float32
        )

        obs, reward, terminated, truncated, info = env.step(
            action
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

            print(
                f"Episode ended at step {step + 1}"
            )

            break

    final_x = float(
        env.robot.data.qpos[0]
    )

    print("\nRESULT")
    print("Initial X :", initial_x)
    print("Final X   :", final_x)
    print("Distance  :", final_x - initial_x)

    env.close()


if __name__ == "__main__":

    for name, joints in LEGS.items():

        run_test(
            name,
            joints
        )
