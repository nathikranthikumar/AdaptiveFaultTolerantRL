"""
Action Manager for quadruped locomotion.
Responsible for processing policy actions before
they are sent to the robot.
"""

import numpy as np


class ActionManager:

    def __init__(self):
        self.action_scale = 0.5

    def process_action(self, action):
        """
        Scale and clip actions.
        """
        action = np.asarray(action, dtype=np.float32)
        action = np.clip(action, -1.0, 1.0)
        action = action * self.action_scale
        return action
