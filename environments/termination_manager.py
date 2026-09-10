"""
Episode termination manager.
"""

import numpy as np
import mujoco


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

        qpos = self.robot.data.qpos

        base_height = float(qpos[2])

        quat = np.array(qpos[3:7])

        rotation = np.zeros(9)

        mujoco.mju_quat2Mat(
            rotation,
            quat
        )

        R = rotation.reshape(3, 3)

        roll = np.degrees(
            np.arctan2(
                R[2, 1],
                R[2, 2]
            )
        )

        pitch = np.degrees(
            np.arcsin(
                np.clip(
                    -R[2, 0],
                    -1.0,
                    1.0
                )
            )
        )

        body_up = R[2, 2]

        # -----------------------------------------------------
        # Diagnostic termination checks
        # -----------------------------------------------------

        if base_height < 0.12:

            print(
                f"\n[TERMINATED] Low height: "
                f"height={base_height:.4f}"
            )

            return True

        if body_up < 0.0:

            print(
                f"\n[TERMINATED] Upside down: "
                f"body_up={body_up:.4f}"
            )

            return True

        if abs(roll) > 50:

            print(
                f"\n[TERMINATED] Excessive roll: "
                f"roll={roll:.2f} deg"
            )

            return True

        if abs(pitch) > 50:

            print(
                f"\n[TERMINATED] Excessive pitch: "
                f"pitch={pitch:.2f} deg"
            )

            return True

        return False

    def truncated(self):

        return self.current_step >= self.max_steps
