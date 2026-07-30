import numpy as np


class LocomotionMetrics:

    def __init__(self):

        self.reset()

    def reset(self):

        self.rewards = []
        self.base_x = []
        self.base_height = []
        self.forward_velocity = []

    def update(self, reward, robot):

        self.rewards.append(float(reward))

        self.base_x.append(
            float(robot.data.qpos[0])
        )

        self.base_height.append(
            float(robot.data.qpos[2])
        )

        self.forward_velocity.append(
            float(robot.data.qvel[0])
        )

    def compute(self):

        if len(self.rewards) == 0:

            return {}

        rewards = np.asarray(self.rewards)

        base_x = np.asarray(self.base_x)

        base_height = np.asarray(
            self.base_height
        )

        forward_velocity = np.asarray(
            self.forward_velocity
        )

        distance = (
            base_x[-1] - base_x[0]
        )

        average_velocity = np.mean(
            forward_velocity
        )

        velocity_std = np.std(
            forward_velocity
        )

        minimum_height = np.min(
            base_height
        )

        maximum_height = np.max(
            base_height
        )

        mean_height = np.mean(
            base_height
        )

        height_std = np.std(
            base_height
        )

        return {

            "total_reward":
                float(np.sum(rewards)),

            "distance":
                float(distance),

            "average_forward_velocity":
                float(average_velocity),

            "forward_velocity_std":
                float(velocity_std),

            "mean_base_height":
                float(mean_height),

            "base_height_std":
                float(height_std),

            "minimum_base_height":
                float(minimum_height),

            "maximum_base_height":
                float(maximum_height),

            "episode_length":
                len(rewards),
        }
