import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import numpy as np
import mujoco

from stable_baselines3 import PPO

from environments.quadruped_env import QuadrupedEnv


MODEL_PATH = "logs/healthy_ppo_baseline_v3/healthy_ppo_final"
model = PPO.load(
    MODEL_PATH,
    device="cpu"
)

NUM_EPISODES = 10
MAX_STEPS = 1000


def get_roll_pitch(robot):

    quat = robot.data.qpos[3:7]

    w, x, y, z = quat

    roll = np.arctan2(
        2.0 * (w * x + y * z),
        1.0 - 2.0 * (x * x + y * y)
    )

    pitch = np.arcsin(
        np.clip(
            2.0 * (w * y - z * x),
            -1.0,
            1.0
        )
    )

    return np.degrees(roll), np.degrees(pitch)


print("=" * 70)
print("HEALTHY PPO POLICY EVALUATION")
print("=" * 70)

model = PPO.load(MODEL_PATH)

env = QuadrupedEnv(randomize_faults=False)
env.command_manager.set_fixed_command(0.2)

episode_rewards = []
episode_lengths = []
episode_distances = []
episode_velocities = []

falls = 0

for episode in range(NUM_EPISODES):

    obs, info = env.reset()

    total_reward = 0.0
    distance = 0.0
    velocity_sum = 0.0

    terminated = False
    truncated = False

    print("\n" + "-" * 70)
    print(f"EPISODE {episode + 1}")

    for step in range(MAX_STEPS):

        action, _ = model.predict(
            obs,
            deterministic=True
        )

        obs, reward, terminated, truncated, info = env.step(action)

        total_reward += float(reward)

        vx = float(
            env.robot.get_base_body_velocity()[0]
        )

        velocity_sum += vx

        distance += vx * env.robot.model.opt.timestep * 10

        if step % 100 == 0:

            roll, pitch = get_roll_pitch(
                env.robot
            )

            height = float(
                env.robot.data.qpos[2]
            )

            print(
                f"step={step:4d} "
                f"height={height:.3f} "
                f"vx={vx:.3f} "
                f"roll={roll:.1f} "
                f"pitch={pitch:.1f}"
            )

        if terminated:

            falls += 1

            print(
                f"TERMINATED at step {step}"
            )

            break

        if truncated:

            print(
                f"TIME LIMIT reached at step {step}"
            )

            break

    length = step + 1

    mean_velocity = velocity_sum / length

    episode_rewards.append(total_reward)
    episode_lengths.append(length)
    episode_distances.append(distance)
    episode_velocities.append(mean_velocity)

    print(
        f"Episode reward   : {total_reward:.3f}"
    )

    print(
        f"Episode length   : {length}"
    )

    print(
        f"Distance         : {distance:.3f} m"
    )

    print(
        f"Mean velocity    : {mean_velocity:.3f} m/s"
    )


print("\n")
print("=" * 70)
print("HEALTHY PPO EVALUATION SUMMARY")
print("=" * 70)

print(
    f"Mean reward       : "
    f"{np.mean(episode_rewards):.3f}"
)

print(
    f"Mean episode len  : "
    f"{np.mean(episode_lengths):.1f}"
)

print(
    f"Mean distance     : "
    f"{np.mean(episode_distances):.3f} m"
)

print(
    f"Mean velocity     : "
    f"{np.mean(episode_velocities):.3f} m/s"
)

print(
    f"Fall rate         : "
    f"{falls / NUM_EPISODES * 100:.1f}%"
)

print("=" * 70)

env.close()
