import gymnasium as gym
import numpy as np

from robots.spot_robot import SpotRobot
from observations.observation_manager import ObservationManager
from rewards.reward_manager import RewardManager
from environments.termination_manager import TerminationManager
from environments.command_manager import CommandManager

class QuadrupedEnv(gym.Env):

    metadata = {"render_modes": ["human"]}

    def __init__(self):

        super().__init__()

        self.robot = SpotRobot()

        # 1. Command manager FIRST
        self.command_manager = CommandManager()

        # 2. Observation manager
        self.observation_manager = ObservationManager(
            self.robot,
            self.command_manager
        )

        # 3. Reward manager
        self.reward_manager = RewardManager(
            self.robot,
            self.command_manager
        )

        # 4. Termination manager
        self.termination_manager = TerminationManager(
            self.robot
        )
        
        
    def reset(self, seed=None, options=None):

        super().reset(seed=seed)

        self.robot.reset()
        self.command_manager.reset()
        self.termination_manager.reset()

        observation = self.observation_manager.get_observation()

        info = {}

        return observation, info
        
        
    def step(self, action):

        self.robot.apply_action(action)
        self.observation_manager.update_previous_action(action)
        self.robot.step()

        observation = self.observation_manager.get_observation()

        #reward = 0.0
        reward = self.reward_manager.compute_reward(action)
        self.termination_manager.step()

        terminated = self.termination_manager.terminated()

        truncated = self.termination_manager.truncated()
        #terminated = False
        #truncated = False

        info = {}

        return observation, reward, terminated, truncated, info
