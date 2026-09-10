import numpy as np

from environments.quadruped_env import QuadrupedEnv


LEGS = {
    "FRONT_LEFT": [0, 1, 2],
    "FRONT_RIGHT": [3, 4, 5],
    "REAR_LEFT": [6, 7, 8],
    "REAR_RIGHT": [9, 10, 11],
}


def get_roll_pitch(robot):

    quat = robot.data.qpos[3:7]

    w, x, y, z = quat

    roll = np.arctan2(
        2.0 * (w * x + y * z),
        1.0 - 2.0 * (x * x + y * y),
    )

    pitch = np.arcsin(
        np.clip(
            2.0 * (w * y - z * x),
            -1.0,
            1.0,
        )
    )

    return (
        np.degrees(roll),
        np.degrees(pitch),
    )


HOME = np.array([
    0.0, 1.04, -1.80,
    0.0, 1.04, -1.80,
    0.0, 1.04, -1.80,
    0.0, 1.04, -1.80,
], dtype=np.float32)


for name, failed_leg in LEGS.items():

    print("\n" + "=" * 70)
    print(name)
    print("=" * 70)

    env = QuadrupedEnv(
        randomize_faults=False
    )

    env.enable_mid_episode_fault = False
    env.reset()

    env.set_fault(
        fault_type="leg_dead",
        leg_joints=failed_leg,
        severity=1.0,
    )

    alive_steps = 0

    for step in range(300):

        # Nominal posture first.
        action = HOME.copy()

        obs, reward, terminated, truncated, info = (
            env.step(action)
        )

        alive_steps += 1

        if step % 25 == 0:

            roll, pitch = get_roll_pitch(
                env.robot
            )

            print(
                f"step={step:3d} "
                f"height={env.robot.data.qpos[2]:.3f} "
                f"roll={roll:6.2f} "
                f"pitch={pitch:6.2f}"
            )

        if terminated or truncated:
            break

    print(
        f"Alive steps: {alive_steps}/300"
    )

    env.robot.restore_all_actuators()
