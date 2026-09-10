"""
Individual reward terms for quadruped locomotion.
"""

import numpy as np


# =========================================================
# Forward velocity tracking
# =========================================================

def forward_velocity_reward(robot, command):
    """
    Reward accurate forward velocity tracking.

    The reward is:
        - zero when stationary,
        - highest near the commanded velocity,
        - reduced for slow motion,
        - reduced for overspeed,
        - strongly suppressed for backward motion.
    """

    actual_velocity = float(
        robot.get_base_body_velocity()[0]
    )

    target_velocity = float(command[0])

    if target_velocity <= 0.0:
        return 0.0

    # -----------------------------------------------------
    # Velocity tracking
    # -----------------------------------------------------

    error = actual_velocity - target_velocity

    sigma = 0.08

    tracking_reward = np.exp(
        -(error ** 2) /
        (2.0 * sigma ** 2)
    )

    # -----------------------------------------------------
    # Forward-motion requirement
    # -----------------------------------------------------

    velocity_ratio = np.clip(
        actual_velocity / target_velocity,
        0.0,
        1.0,
    )

    # Prevent stationary behavior from receiving reward.
    locomotion_reward = (
        tracking_reward *
        velocity_ratio
    )

    # -----------------------------------------------------
    # Backward motion penalty
    # -----------------------------------------------------

    if actual_velocity < 0.0:
        locomotion_reward *= 0.05

    return float(
        np.clip(
            locomotion_reward,
            0.0,
            1.0,
        )
    )


# =========================================================
# Survival
# =========================================================

def survival_reward():
    """
    Small positive reward for remaining alive.
    """

    return 1.0


# =========================================================
# Action regularization
# =========================================================

def action_penalty(action):
    """
    Penalize unnecessarily large control commands.
    """

    return float(-0.0002 * np.sum(
        np.square(action)
    ))


# =========================================================
# Fall penalty
# =========================================================

def fall_penalty(robot):
    height = float(robot.data.qpos[2])

    rotation_matrix = robot.data.xmat[1].reshape(3, 3)

    roll = np.degrees(
        np.arctan2(
            rotation_matrix[2, 1],
            rotation_matrix[2, 2],
        )
    )

    pitch = np.degrees(
        np.arctan2(
            -rotation_matrix[2, 0],
            np.sqrt(
                rotation_matrix[2, 1] ** 2
                + rotation_matrix[2, 2] ** 2
            ),
        )
    )

    if height < 0.20:
        return -50.0

    if abs(roll) > 50.0:
        return -50.0

    if abs(pitch) > 50.0:
        return -50.0

    return 0.0


# =========================================================
# Upright posture reward
# =========================================================

def upright_reward(robot):
    """
    Strongly encourage a level body posture.
    """

    quat = robot.data.qpos[3:7]

    w, x, y, z = quat

    roll = np.arctan2(
        2.0 * (w * x + y * z),
        1.0 - 2.0 * (x * x + y * y),
    )

    pitch = np.arcsin(
        np.clip(
            2.0 * (w * y - z * x),
            -1.0,
            1.0,
        )
    )

    # Stronger than the previous formulation.
    return float(
        np.exp(
            -8.0 *
            (roll ** 2 + pitch ** 2)
        )
    )


# =========================================================
# Body height reward
# =========================================================

def height_reward(robot):
    """
    Encourage nominal body height.
    """

    height = float(
        robot.data.qpos[2]
    )

    target_height = 0.44

    return float(
        np.exp(
            -30.0 *
            (height - target_height) ** 2
        )
    )


# =========================================================
# Angular velocity penalty
# =========================================================

def angular_velocity_penalty(robot):
    """
    Penalize excessive body angular velocity.
    """

    omega = robot.get_base_angular_velocity()

    return float(
        -0.02 *
        np.sum(
            np.square(omega)
        )
    )
