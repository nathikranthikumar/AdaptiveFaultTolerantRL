"""
Curriculum Manager
Gradually increases locomotion difficulty.
"""


class CurriculumManager:

    def __init__(self):

        self.iteration = 0

        self.max_velocity = 0.2

    def update(self):

        self.iteration += 1

        self.max_velocity = min(
            0.8,
            0.2 + self.iteration * 0.0002
        )

    def get_max_velocity(self):

        return self.max_velocity
