"""
Individual reward terms for quadruped locomotion.
"""

import numpy as np


def forward_velocity_reward(robot, command):
    """
    Reward tracking the commanded forward velocity.
    """

    actual_velocity = robot.data.qvel[0]

    target_velocity = command[0]

    error = abs(actual_velocity - target_velocity)

    return np.exp(-2.0 * error)


def survival_reward():
    """
    Small positive reward for staying alive.
    """
    return 1.0


def action_penalty(action):
    """
    Penalize large control commands.
    """
    return -0.001 * np.sum(np.square(action))


def fall_penalty(robot):
    """
    Penalize if the robot falls below a height threshold.
    """
    base_height = robot.data.qpos[2]

    if base_height < 0.20:
        return -100.0

    return 0.0
