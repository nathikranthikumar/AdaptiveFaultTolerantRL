"""
Action Manager for quadruped locomotion.
Responsible for processing policy actions before
they are sent to the robot.
"""

import numpy as np


class ActionManager:

    def __init__(self):
        self.action_scale = 0.40

    def process_action(self, action):
        """
        Scale and clip actions.
        """
        action = np.asarray(action, dtype=np.float32)
        action = np.clip(action, -1.0, 1.0)
        HOME = np.array([
            0.0, 1.04, -1.80,
            0.0, 1.04, -1.80,
            0.0, 1.04, -1.80,
            0.0, 1.04, -1.80,
        ], dtype=np.float32)

        action = HOME + action * self.action_scale
        #action = action * self.action_scale
        #return action
        LOW = np.array([
        -0.785398,
        -0.898845,
        -2.7929,
        -0.785398,
        -0.898845,
        -2.7929,
        -0.785398,
        -0.898845,
        -2.7929,
        -0.785398,
        -0.898845,
        -2.7929,
        ], dtype=np.float32)

        HIGH = np.array([
        0.785398,
        2.29511,
        -0.254402,
        0.785398,
        2.24363,
        -0.255648,
        0.785398,
        2.29511,
        -0.247067,
        0.785398,
        2.29511,
        -0.248282,
        ], dtype=np.float32)

        action = np.clip(action, LOW, HIGH)

        return action
