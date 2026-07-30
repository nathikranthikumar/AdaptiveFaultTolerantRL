"""
Individual reward terms for quadruped locomotion.
"""

import numpy as np


def forward_velocity_reward(robot, command):
    """
    Reward tracking the commanded forward velocity.
    The forward velocity is measured in the robot body frame.
    """

    actual_velocity = robot.get_base_body_velocity()[0]

    target_velocity = command[0]

    error = actual_velocity - target_velocity

    return np.exp(-2.0 * np.square(error))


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
