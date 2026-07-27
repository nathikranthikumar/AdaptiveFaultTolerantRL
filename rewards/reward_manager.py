"""
Reward manager for quadruped locomotion.
"""
import numpy as np

from rewards.reward_terms import (
    forward_velocity_reward,
    survival_reward,
    action_penalty,
    fall_penalty,
)


class RewardManager:

    def __init__(self, robot, command_manager):
        self.robot = robot
        self.command_manager = command_manager

    def compute_reward(self, action):

        command = self.command_manager.get_command()

        reward = 0.0

        reward += forward_velocity_reward(
            self.robot,
            command
        )

        reward += survival_reward()

        reward += action_penalty(action)

        reward += fall_penalty(self.robot)

        return reward
