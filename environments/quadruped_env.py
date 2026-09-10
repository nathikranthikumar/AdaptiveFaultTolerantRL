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

    def __init__(self, randomize_faults=True, front_leg_pretrain = False, three_leg_pretrain=False,):

        super().__init__()

        self.fault_statistics = {
            "none": 0,
            "single": 0,
            "leg_dead": 0,
        }
        self.randomize_faults = randomize_faults
        self.training_steps = 0
        self.enable_mid_episode_fault = True
        self.three_leg_pretrain = three_leg_pretrain
        self.front_leg_pretrain = front_leg_pretrain

        self.episode_step = 0
        self.failure_trigger_step = 250
        self.training_failure_counter = 0
        self.failure_triggered = False
        self.failure_leg = None
        self.forced_failure_leg = None
        #self.three_leg_training_probability = 0.30
        #self.failure_at_reset = False

        self.leg_names = [
            "FRONT_LEFT",
            "FRONT_RIGHT",
            "REAR_LEFT",
            "REAR_RIGHT",
        ]

        self.leg_joints = [
            [0, 1, 2],
            [3, 4, 5],
            [6, 7, 8],
            [9, 10, 11],
        ]

        # Observation: 49-dimensional vector
        self.observation_space = spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=(50,),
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
        self.fault_injector = FaultInjector(robot=self.robot)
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
        #self.leg_failure_counter = np.zeros(
         #   4,
          #  dtype=np.int64
        #)
        self.leg_failure_counter = {
            "FRONT_LEFT": 0,
            "FRONT_RIGHT": 0,
            "REAR_LEFT": 0,
            "REAR_RIGHT": 0,
        }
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
    def set_multi_fault(
        self,
        fault_type,
        joint_ids,
        severity=1.0,
    ):
        self.fault_injector.configure(
            fault_type=fault_type,
            joint_ids=joint_ids,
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
    def randomize_fault(self):
        """
        Curriculum-based fault randomization.

        Training curriculum
        -------------------
        0 - 100k:
            70% healthy
            30% single-actuator fault
             0% complete-leg failure

        100k - 300k:
            40% healthy
            20% single-actuator fault
            40% complete-leg failure

        300k - 500k:
            25% healthy
            15% single-actuator fault
            60% complete-leg failure
        >500k:
            20% healthy
            10% single-actuator fault
            70% complete-leg failure
        """

        # ---------------------------------------------------------
        # Determine curriculum probabilities
        # ---------------------------------------------------------

        if self.training_steps < 100_000:

            healthy_probability = 0.70
            leg_failure_probability = 0.00

        elif self.training_steps < 300_000:

            healthy_probability = 0.40
            leg_failure_probability = 0.40

        elif self.training_steps < 500_000:

            healthy_probability = 0.25
            leg_failure_probability = 0.60

        else:

            healthy_probability = 0.20
            leg_failure_probability = 0.70

        # ---------------------------------------------------------
        # Select episode type
        # ---------------------------------------------------------

        random_value = np.random.random()

        # ---------------------------------------------------------
        # Healthy episode
        # ---------------------------------------------------------

        if random_value < healthy_probability:

            self.set_fault(
                fault_type="none"
            )

            return

        # ---------------------------------------------------------
        # Complete leg failure
        # ---------------------------------------------------------

        if (
            random_value
            < healthy_probability + leg_failure_probability
        ):

            leg_names = [
                "FRONT_LEFT",
                "FRONT_RIGHT",
                "REAR_LEFT",
                "REAR_RIGHT",
            ]
            legs = [
                [0, 1, 2],       # Front Left
                [3, 4, 5],       # Front Right
                [6, 7, 8],       # Rear Left
                [9, 10, 11],     # Rear Right
            ]

            # Select the least-used leg.
            #min_count = np.min(self.leg_failure_counter)

            #candidate_legs = np.where(
             #   self.leg_failure_counter == min_count
            #)[0]

            #selected_leg = np.random.choice(
             #   candidate_legs
            #)
            counts = np.array([
                self.leg_failure_counter[name]
                for name in leg_names
            ])

            min_count = counts.min()

            candidate_indices = np.where(
                counts == min_count
            )[0]

            selected_index = np.random.choice(
                candidate_indices
            )

            selected_name = leg_names[selected_index]
            selected_leg = legs[selected_index]
            self.leg_failure_counter[selected_name] += 1
            #selected_leg = np.random.randint(
                         #   0,
                        #    len(legs)
                       # )

            leg_joints = selected_leg

            self.set_fault(
                fault_type="leg_dead",
                leg_joints=leg_joints,
                severity=1.0,
            )

            return

        # ---------------------------------------------------------
        # Single actuator fault
        # ---------------------------------------------------------

        fault_type = np.random.choice([
            "weak",
            "dead",
            "noisy",
            "stuck",
        ])

        # ---------------------------------------------------------
        # Severity curriculum
        # ---------------------------------------------------------

        if self.training_steps < 100_000:

            severity = np.random.uniform(
                0.20,
                0.40
            )

        elif self.training_steps < 300_000:

            severity = np.random.uniform(
                0.30,
                0.60
            )

        else:

            severity = np.random.uniform(
                0.50,
                1.00
            )

        # ---------------------------------------------------------
        # Select affected actuator
        # ---------------------------------------------------------

        joint = np.random.randint(
            0,
            12
        )

        self.set_fault(
            fault_type=fault_type,
            joint_id=joint,
            severity=severity,
        )
    def reset(self, seed=None, options=None):

        super().reset(seed=seed)

        self.robot.reset()
        self.fault_injector.reset()
        self.observation_manager.reset()
        self.curriculum_manager.update()

        self.episode_step = 0
        self.failure_triggered = False
        self.failure_leg = None
        self.failure_at_reset = False

        # ---------------------------------------------------------
        # THREE-LEG PRETRAINING
        # ---------------------------------------------------------
        if self.front_leg_pretrain:

            # Train specifically on the difficult front-leg failures.
            selected_index = np.random.choice(
                [0, 1]
            )

            selected_name = self.leg_names[selected_index]
            selected_leg = self.leg_joints[selected_index]

            self.set_fault(
                fault_type="leg_dead",
                leg_joints=selected_leg,
                severity=1.0,
            )

            self.failure_leg = selected_name
            self.failure_triggered = True
            self.failure_at_reset = True
            self.failure_trigger_step = 0
        elif self.three_leg_pretrain:

            selected_index = np.random.randint(0, 4)

            selected_name = self.leg_names[selected_index]
            selected_leg = self.leg_joints[selected_index]

            self.set_fault(
                fault_type="leg_dead",
                leg_joints=selected_leg,
                severity=1.0,
            )

            self.failure_leg = selected_name
            self.failure_triggered = True
            self.failure_at_reset = True
            self.failure_trigger_step = 0

        # ---------------------------------------------------------
        # NORMAL MID-EPISODE TRAINING
        # ---------------------------------------------------------
        else:

            self.failure_trigger_step = np.random.randint(
                200,
                351,
            )

            # Every normal episode starts healthy.
            self.set_fault(
                fault_type="none"
            )

        self.command_manager.reset()
        self.termination_manager.reset()

        observation = self.observation_manager.get_observation()

        return observation, {}

    def inject_mid_episode_leg_failure(self):
        """
        Inject one complete leg failure during locomotion.
        Training:
            Front-left  = 35%
            Front-right = 35%
            Rear-left   = 15%
            Rear-right  = 15%

        Evaluation:
            forced_failure_leg selects the exact leg.
        """

        # ---------------------------------------------------------
        # Select leg
        # ---------------------------------------------------------

        if self.forced_failure_leg is not None:

            selected_index = int(
                self.forced_failure_leg
            )

        else:

            #selected_index = self.training_failure_counter % 4
            #self.training_failure_counter += 1
            selected_index = np.random.choice(4, p=[
                0.25,  # FRONT_LEFT
                0.25,  # FRONT_RIGHT
                0.25,  # REAR_LEFT
                0.25,  # REAR_RIGHT
            ])
        # ---------------------------------------------------------
        # Resolve selected leg
        # ---------------------------------------------------------

        selected_name = self.leg_names[
            selected_index
        ]

        selected_leg = self.leg_joints[
            selected_index
        ]

        # ---------------------------------------------------------
        # APPLY THE PHYSICAL FAILURE
        # ---------------------------------------------------------

        self.set_fault(
            fault_type="leg_dead",
            leg_joints=selected_leg,
            severity=1.0,
        )

        # ---------------------------------------------------------
        # Update bookkeeping
        # ---------------------------------------------------------

        self.leg_failure_counter[
            selected_name
        ] += 1

        self.failure_leg = selected_name
        self.failure_triggered = True

    def step(self, action):

        #self.robot.apply_action(action)
        self.training_steps += 1
        self.episode_step += 1

        # ---------------------------------------------------------
        # MID-EPISODE COMPLETE LEG FAILURE
        # ---------------------------------------------------------

        if (
            self.enable_mid_episode_fault
            and not self.failure_triggered
            and self.episode_step >= self.failure_trigger_step
        ):
            self.inject_mid_episode_leg_failure()

        processed_action = self.action_manager.process_action(
            action
        )

        faulted_action = self.fault_injector.apply(
            processed_action
        )

        # Restore nominal actuator configuration first
        self.robot.restore_all_actuators()

        # Disable failed actuators
        if self.fault_injector.fault_type in (
             "dead",
             "leg_dead",
        ):

            affected_joints = (
                self.fault_injector.get_affected_joints()
            )

            self.robot.disable_actuators(
                affected_joints
            )

        self.robot.apply_action(
            faulted_action
        )

        self.observation_manager.update_previous_action(processed_action)
        self.robot.step()

        observation = self.observation_manager.get_observation()

        #reward = 0.0
        recovery_step = 0

        if self.failure_triggered:
            recovery_step = (
                self.episode_step - self.failure_trigger_step
            )
            if self.three_leg_pretrain or self.front_leg_pretrain:
                recovery_step = 61
        reward = float(self.reward_manager.compute_reward(faulted_action, post_failure=self.failure_triggered, recovery_step=recovery_step,))
        self.termination_manager.step()

        terminated = bool(self.termination_manager.terminated())

        truncated = bool(self.termination_manager.truncated())
        #terminated = False
        #truncated = False

        info = {"fault_active": bool(self.failure_triggered),
            "failure_leg": self.failure_leg,
            "recovery_step": int(recovery_step),}

        return observation, reward, terminated, truncated, info
