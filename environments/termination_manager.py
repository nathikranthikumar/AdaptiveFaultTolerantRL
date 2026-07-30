"""
Episode termination manager.
"""


class TerminationManager:

    def __init__(self, robot):

        self.robot = robot

        self.max_steps = 1000
        self.current_step = 0

    def reset(self):
        self.current_step = 0

    def step(self):
        self.current_step += 1

    def terminated(self):
        """
        Episode ends if robot falls.
        """
        base_height = float(self.robot.data.qpos[2])

        return bool(base_height < 0.20)

    def truncated(self):
        """
        Episode ends after maximum episode length.
        """
        return bool(self.current_step >= self.max_steps)
