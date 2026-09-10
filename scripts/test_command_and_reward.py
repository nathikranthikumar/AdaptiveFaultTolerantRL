import numpy as np
import os
import sys

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)
from environments.quadruped_env import QuadrupedEnv


env = QuadrupedEnv(randomize_faults=False)

obs, info = env.reset()

print("=" * 70)
print("COMMAND / REWARD DIAGNOSTIC")
print("=" * 70)

command = env.command_manager.get_command()

print("\nCommand:")
print(command)

print("\nCommand shape:")
print(command.shape)

print("\nInitial robot state:")
print("height =", env.robot.data.qpos[2])
print(
    "velocity =",
    env.robot.get_base_body_velocity()
)

print("\nReward breakdown:")

from rewards.reward_terms import (
    forward_velocity_reward,
    survival_reward,
    action_penalty,
    fall_penalty,
    upright_reward,
    height_reward,
    angular_velocity_penalty,
)

action = np.zeros(12, dtype=np.float32)

processed_action = env.action_manager.process_action(action)

print(
    "forward velocity reward =",
    forward_velocity_reward(
        env.robot,
        command,
    )
)

print(
    "survival reward =",
    survival_reward()
)

print(
    "upright reward =",
    upright_reward(env.robot)
)

print(
    "height reward =",
    height_reward(env.robot)
)

print(
    "angular velocity penalty =",
    angular_velocity_penalty(env.robot)
)

print(
    "action penalty =",
    action_penalty(processed_action)
)

print(
    "fall penalty =",
    fall_penalty(env.robot)
)

total = env.reward_manager.compute_reward(
    processed_action
)

print("\nTotal reward =", total)

print("\n" + "=" * 70)
