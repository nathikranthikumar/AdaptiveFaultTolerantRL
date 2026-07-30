import gymnasium as gym
from gymnasium import spaces
import numpy as np

from robots.spot_robot import SpotRobot
from observations.observation_manager import ObservationManager
from rewards.reward_manager import RewardManager
from environments.termination_manager import TerminationManager
from curriculum.curriculum_manager import CurriculumManager
from environments.command_manager import CommandManager
from actions.action_manager import ActionManager
from faults.fault_injector import FaultInjector


class QuadrupedEnv(gym.Env):

    metadata = {"render_modes": ["human"]}

    def __init__(self):

        super().__init__()
        # Observation: 49-dimensional vector
        self.observation_space = spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=(49,),
            dtype=np.float32,
        )

       # Action: 12 joint commands
        self.action_space = spaces.Box(
            low=-1.0,
            high=1.0,
            shape=(12,),
            dtype=np.float32,
        )

        self.robot = SpotRobot()
        
        self.curriculum_manager = CurriculumManager()

        self.command_manager = CommandManager(
            self.curriculum_manager
        )

        # 1. Command manager FIRST
        #self.command_manager = CommandManager()
        
        self.action_manager = ActionManager()
        self.fault_injector = FaultInjector()
        self.fault_injector.configure(
            fault_type="none"
        )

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
        
    def set_fault(
        self,
        fault_type="none",
        joint_id=None,
        leg_joints=None,
        severity=1.0,
    ):
        self.fault_injector.configure(
            fault_type=fault_type,
            joint_id=joint_id,
            leg_joints=leg_joints,
            severity=severity,
        )
    def set_leg_fault(
        self,
        fault_type,
        leg_joints,
        severity=1.0,
    ):
        """
        Configure a complete leg fault.
        """

        self.fault_injector.configure(
            fault_type=fault_type,
            leg_joints=leg_joints,
            severity=severity,
        )
        
    def reset(self, seed=None, options=None):

        super().reset(seed=seed)

        self.robot.reset()
        self.curriculum_manager.update()
        self.command_manager.reset()
        self.termination_manager.reset()

        observation = self.observation_manager.get_observation()

        info = {}

        return observation, info
        
        
    def step(self, action):

        #self.robot.apply_action(action)
        processed_action = self.action_manager.process_action(action)
        
        faulted_action = self.fault_injector.apply(
            processed_action
        )

        self.robot.apply_action(faulted_action)
        
        self.observation_manager.update_previous_action(processed_action)
        self.robot.step()

        observation = self.observation_manager.get_observation()

        #reward = 0.0
        reward = float(self.reward_manager.compute_reward(processed_action))
        self.termination_manager.step()

        terminated = bool(self.termination_manager.terminated())

        truncated = bool(self.termination_manager.truncated())
        #terminated = False
        #truncated = False

        info = {}

        return observation, reward, terminated, truncated, info
