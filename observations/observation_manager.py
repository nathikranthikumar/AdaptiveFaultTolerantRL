import numpy as np


class ObservationManager:
    """
    Builds the observation vector from the robot state.
    """

    def __init__(self, robot, command_manager):
        self.robot = robot
        self.command_manager = command_manager
        command = self.command_manager.get_command()

        self.previous_action = np.zeros(12, dtype=np.float32)
        
    def update_previous_action(self, action):
        self.previous_action = action.copy()
    
    def get_observation(self):
        

        obs = np.concatenate([
           
            self.robot.get_base_orientation(),

            self.robot.get_base_linear_velocity(),

            self.robot.get_base_angular_velocity(),

            self.robot.get_joint_positions(),

            self.robot.get_joint_velocities(),

            self.previous_action,

            self.command_manager.get_command()
           
        ]).astype(np.float32)

        return obs
