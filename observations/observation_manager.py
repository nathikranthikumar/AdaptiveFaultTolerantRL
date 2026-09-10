import numpy as np


class ObservationManager:
    """
    Builds the observation vector from the robot state.
    """

    def __init__(self, robot, command_manager):
        self.robot = robot
        self.command_manager = command_manager

        self.previous_action = np.zeros(
            12,
            dtype=np.float32
        )

    def reset(self):
        """
        Reset episode-dependent observation state.
        """
        self.previous_action = np.zeros(
            12,
            dtype=np.float32
        )

    def update_previous_action(self, action):
        self.previous_action = np.asarray(
            action,
            dtype=np.float32
        ).copy()

    def get_observation(self):

        body_velocity = (
            self.robot.get_base_body_velocity()
        )

        base_height = np.array([
            float(self.robot.data.qpos[2])
        ])

        obs = np.concatenate([

            # Base orientation
            self.robot.get_base_orientation(),

            # Base velocity expressed in body frame
            body_velocity,

            # Base angular velocity
            self.robot.get_base_angular_velocity(),

            # Base height
            base_height,

            # Joint positions
            self.robot.get_joint_positions(),

            # Joint velocities
            self.robot.get_joint_velocities(),

            # Previous action
            self.previous_action,

            # Command
            self.command_manager.get_command(),

        ]).astype(np.float32)

        return obs
