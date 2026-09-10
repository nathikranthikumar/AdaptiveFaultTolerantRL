from pathlib import Path

import mujoco

from robots.base_robot import BaseRobot


class SpotRobot(BaseRobot):

    def __init__(self):

        model_path = (
            Path(__file__).resolve().parents[1]
            / "assets"
            / "robots"
            / "mujoco_menagerie"
            / "boston_dynamics_spot"
            / "scene.xml"
        )

        self.model = mujoco.MjModel.from_xml_path(
            str(model_path)
        )

        self.data = mujoco.MjData(self.model)

        # ---------------------------------------------------------
        # Save original actuator parameters
        # ---------------------------------------------------------

        self.original_gainprm = (
            self.model.actuator_gainprm.copy()
        )

        self.original_biasprm = (
            self.model.actuator_biasprm.copy()
        )

        super().__init__(
            self.model,
            self.data
        )

    # =============================================================
    # RESET
    # =============================================================

    def reset(self):

        # Restore actuator parameters first
        self.restore_all_actuators()

        mujoco.mj_resetData(
            self.model,
            self.data,
        )

        mujoco.mj_resetDataKeyframe(
            self.model,
            self.data,
            0,
        )

        mujoco.mj_forward(
            self.model,
            self.data,
        )

    # =============================================================
    # ACTUATOR FAULT CONTROL
    # =============================================================

    def disable_actuators(self, actuator_ids):

        """
        Disable actuator control authority.

        A disabled actuator has zero position-control gain
        and therefore cannot actively generate the normal
        position-control torque.
        """

        for actuator_id in actuator_ids:

            if actuator_id < 0 or actuator_id >= self.model.nu:
                raise ValueError(
                    f"Invalid actuator ID: {actuator_id}"
                )

            self.model.actuator_gainprm[
                actuator_id, :
            ] = 0.0

            self.model.actuator_biasprm[
                actuator_id, :
            ] = 0.0

    def restore_actuators(self, actuator_ids):

        """
        Restore the original actuator parameters.
        """

        for actuator_id in actuator_ids:

            if actuator_id < 0 or actuator_id >= self.model.nu:
                raise ValueError(
                    f"Invalid actuator ID: {actuator_id}"
                )

            self.model.actuator_gainprm[
                actuator_id, :
            ] = self.original_gainprm[
                actuator_id, :
            ]

            self.model.actuator_biasprm[
                actuator_id, :
            ] = self.original_biasprm[
                actuator_id, :
            ]

    def restore_all_actuators(self):

        """
        Restore all actuators to their original
        MuJoCo model parameters.
        """

        self.model.actuator_gainprm[:] = (
            self.original_gainprm
        )

        self.model.actuator_biasprm[:] = (
            self.original_biasprm
        )

    # =============================================================
    # SIMULATION
    # =============================================================

    def step(self):

        for _ in range(10):

            mujoco.mj_step(
                self.model,
                self.data,
            )

    # =============================================================
    # ACTION
    # =============================================================

    def apply_action(self, action):

        self.data.ctrl[:] = action

    # =============================================================
    # OBSERVATION
    # =============================================================

    def get_observation(self):

        return {
            "qpos": self.data.qpos.copy(),
            "qvel": self.data.qvel.copy(),
        }

    def get_joint_positions(self):

        return self.data.qpos[7:].copy()

    def get_joint_velocities(self):

        return self.data.qvel[6:].copy()

    def get_base_orientation(self):

        return self.data.qpos[3:7].copy()

    def get_base_linear_velocity(self):

        return self.data.qvel[0:3].copy()

    def get_base_body_velocity(self):

        world_velocity = self.data.qvel[0:3].copy()

        rotation = self.data.xmat[1].reshape(3, 3)

        body_velocity = rotation.T @ world_velocity

        return body_velocity

    def get_base_angular_velocity(self):

        return self.data.qvel[3:6].copy()
