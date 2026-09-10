import numpy as np
"""
Reward manager for quadruped locomotion.
"""

from rewards.reward_terms import (
    forward_velocity_reward,
    survival_reward,
    action_penalty,
    fall_penalty,
    upright_reward,
    height_reward,
    angular_velocity_penalty,
)

def post_failure_stability_reward(robot):
    """
    Reward maintaining an upright and sufficiently elevated body
    configuration after complete-leg failure.
    """
    rotation_matrix = robot.data.xmat[1].reshape(3, 3)

    roll = np.arctan2(
        rotation_matrix[2, 1],
        rotation_matrix[2, 2],
    )

    pitch = np.arctan2(
        -rotation_matrix[2, 0],
        np.sqrt(
            rotation_matrix[2, 1] ** 2
            + rotation_matrix[2, 2] ** 2
        ),
    )

    height = float(robot.data.qpos[2])

    orientation_score = np.exp(
        -3.0 * (roll ** 2 + pitch ** 2)
    )

    height_score = np.exp(
        -15.0 * (height - 0.40) ** 2
    )

    return float(
        np.clip(
            orientation_score * height_score,
            0.0,
            1.0,
        )
    )
def get_body_roll_pitch(robot):
    """
    Return body roll and pitch in radians from the MuJoCo body rotation matrix.
    """
    rotation_matrix = robot.data.xmat[1].reshape(3, 3)

    roll = np.arctan2(
        rotation_matrix[2, 1],
        rotation_matrix[2, 2],
    )

    pitch = np.arctan2(
        -rotation_matrix[2, 0],
        np.sqrt(
            rotation_matrix[2, 1] ** 2
            + rotation_matrix[2, 2] ** 2
        ),
    )

    return float(roll), float(pitch)
class RewardManager:

    def __init__(self, robot, command_manager):

        self.robot = robot
        self.command_manager = command_manager

    def compute_reward(self, action, post_failure=False,  recovery_step=0,):

        command = self.command_manager.get_command()

        reward = 0.0

        # =====================================================
        # 1. FORWARD VELOCITY TRACKING
        #    PRIMARY OBJECTIVE
        # =====================================================

        velocity_weight = 2.0
        stability_weight = 0.0

        if post_failure:
            roll, pitch = get_body_roll_pitch(self.robot)
            height = float(self.robot.data.qpos[2])

            stable_state = (
                abs(roll) < np.radians(20.0)
                and abs(pitch) < np.radians(20.0)
                and height > 0.25
            )

            if recovery_step <= 20:
                velocity_weight = 0.25
                stability_weight = 3.0

            elif not stable_state:

                velocity_weight = 0.25
                stability_weight = 3.0

            else:
                velocity_weight = 4.0
                stability_weight = 0.75
        else:
            velocity_weight = 2.0
            stability_weight = 0.0

        reward += velocity_weight * forward_velocity_reward(
            self.robot,
            self.command_manager.get_command(),
        )
        if post_failure:
            reward += stability_weight * post_failure_stability_reward(
                self.robot
            )
        reward += 0.10 * survival_reward()

        reward += 0.80 * upright_reward(self.robot)

        reward += 0.30 * height_reward(self.robot)
        reward += angular_velocity_penalty(self.robot)

        reward += action_penalty(action)

        reward += fall_penalty(self.robot)
        if post_failure:
            if recovery_step <= 30:
                reward += 2.0 * post_failure_stability_reward(
                    self.robot
                )
            else:
                reward += 0.75 * post_failure_stability_reward(
                    self.robot
                )

        return float(reward)
