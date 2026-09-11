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

        forward_velocity = float(
            robot.get_base_body_velocity()[0]
        )

        self.forward_velocity.append(
            forward_velocity
        )

    def compute(self):

        if len(self.rewards) == 0:

            return {
                "total_reward": 0.0,
                "distance": 0.0,
                "net_x_displacement": 0.0,
                "average_forward_velocity": 0.0,
                "forward_velocity_std": 0.0,
                "mean_base_height": 0.0,
                "base_height_std": 0.0,
                "minimum_base_height": 0.0,
                "maximum_base_height": 0.0,
                "episode_length": 0,
            }

        rewards = np.asarray(
            self.rewards,
            dtype=np.float64
        )

        base_x = np.asarray(
            self.base_x,
            dtype=np.float64
        )

        base_height = np.asarray(
            self.base_height,
            dtype=np.float64
        )

        forward_velocity = np.asarray(
            self.forward_velocity,
            dtype=np.float64
        )

        # --------------------------------------------------
        # Net displacement in world X direction
        # --------------------------------------------------

        net_x_displacement = (
            base_x[-1] - base_x[0]
        )

        # --------------------------------------------------
        # Forward velocity statistics
        # --------------------------------------------------

        average_velocity = np.mean(
            forward_velocity
        )

        velocity_std = np.std(
            forward_velocity
        )

        # --------------------------------------------------
        # Velocity-integrated forward distance
        # --------------------------------------------------

        try:
            dt = float(
                robot.model.opt.timestep
            )
        except Exception:
            dt = 0.01

        forward_distance = np.sum(
            np.maximum(
                forward_velocity,
                0.0
            )
        ) * dt

        # --------------------------------------------------
        # Height statistics
        # --------------------------------------------------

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

            # Forward locomotion distance
            "distance":
                float(forward_distance),

            # World-frame X displacement
            "net_x_displacement":
                float(net_x_displacement),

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
