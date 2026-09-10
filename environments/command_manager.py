"""
Velocity command generator.
"""

import numpy as np


class CommandManager:

    def __init__(self, curriculum_manager):

        self.curriculum_manager = curriculum_manager

        self.command = np.zeros(3, dtype=np.float32)

        # None -> random command (training)
        # float -> fixed forward velocity (evaluation)
        self.fixed_command = None

    def reset(self):
        """
        Sample a new command at the beginning of every episode.

        command =
        [forward_velocity,
         lateral_velocity,
         yaw_rate]
        """

        if self.fixed_command is not None:

            self.command[0] = float(self.fixed_command)

        else:

            self.command[0] = 0.20

        self.command[1] = 0.0
        self.command[2] = 0.0

    def set_fixed_command(self, velocity):
        """
        Fix forward velocity for evaluation.
        """

        self.fixed_command = float(velocity)

    def clear_fixed_command(self):
        """
        Return to random commands (training).
        """

        self.fixed_command = None

    def get_command(self):

        return self.command.copy()
