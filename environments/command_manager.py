"""
Velocity command generator.
"""

import numpy as np


class CommandManager:

    def __init__(self, curriculum_manager):
    
        self.curriculum_manager = curriculum_manager
        
        self.command = np.zeros(3, dtype=np.float32)

    def reset(self):
        """
        Sample a new command at the beginning of every episode.

        command =
        [forward_velocity,
         lateral_velocity,
         yaw_rate]
        """

        max_velocity = self.curriculum_manager.get_max_velocity()

        self.command[0] = np.random.uniform(
            0.2,
            max_velocity
        )
        self.command[1] = 0.0

        self.command[2] = 0.0

    def get_command(self):
        return self.command.copy()
