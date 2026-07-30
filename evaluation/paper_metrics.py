"""
Paper evaluation metrics.
"""

import numpy as np


class PaperMetrics:

    def __init__(self):

        self.reset()

    def reset(self):

        self.reward = 0.0
        self.steps = 0

        self.start_x = None
        self.end_x = None

        self.fall = False

    def begin_episode(self, robot):

        self.reward = 0.0
        self.steps = 0

        self.start_x = robot.data.qpos[0]

        self.fall = False

    def update(self, robot, reward, terminated):

        self.reward += reward
        self.steps += 1

        self.end_x = robot.data.qpos[0]

        if terminated:
            self.fall = True

    def results(self):

        distance = self.end_x - self.start_x

        velocity = distance / max(self.steps * 0.02, 1e-6)

        success = 0 if self.fall else 1

        return {

            "reward": self.reward,

            "steps": self.steps,

            "distance": distance,

            "velocity": velocity,

            "fall": int(self.fall),

            "success": success,
        }
