"""
Velocity command generator.
"""

import numpy as np


class CommandManager:

    def __init__(self):

        self.command = np.zeros(3, dtype=np.float32)

    def reset(self):
        """
        Sample a new command at the beginning of every episode.

        command =
        [forward_velocity,
         lateral_velocity,
         yaw_rate]
        """

        self.command[0] = np.random.uniform(0.2, 0.8)

        self.command[1] = 0.0

        self.command[2] = 0.0

    def get_command(self):
        return self.command.copy()
