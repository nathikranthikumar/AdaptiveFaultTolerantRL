"""
Structured actuator fault injection for fault-tolerant locomotion.

Fault model:
    - none
    - weak
    - dead
    - leg_dead
    - noisy
    - stuck

For physical dead/leg-dead faults, actuator authority is disabled
inside the MuJoCo model through SpotRobot.
"""

import numpy as np


class FaultInjector:

    def __init__(self, robot, num_actuators=12):

        self.robot = robot
        self.num_actuators = num_actuators

        # ---------------------------------------------------------
        # Fault state
        # ---------------------------------------------------------

        self.fault_type = "none"
        self.fault_joint = None
        self.fault_leg = None
        self.multi_fault_joints = None

        # ---------------------------------------------------------
        # Fault parameters
        # ---------------------------------------------------------

        self.severity = 1.0
        self.stuck_value = 0.0

    # =============================================================
    # RESET
    # =============================================================

    def reset(self):

        # Always restore the physical actuator model first.
        self.robot.restore_all_actuators()

        self.fault_type = "none"
        self.fault_joint = None
        self.fault_leg = None
        self.multi_fault_joints = None

        self.severity = 1.0
        self.stuck_value = 0.0
        
    def get_affected_joints(self):
        """
        Return the actuator indices currently affected by the fault.
        """

        if self.multi_fault_joints is not None:
            return list(self.multi_fault_joints)

        if self.fault_leg is not None:
            return list(self.fault_leg)

        if self.fault_joint is not None:
            return [self.fault_joint]

        return []    

    # =============================================================
    # CONFIGURE
    # =============================================================

    def configure(
        self,
        fault_type="none",
        joint_id=None,
        joint_ids=None,
        leg_joints=None,
        severity=1.0,
    ):
        """
        Configure the current fault scenario.
        """

        # Always start from a healthy actuator model.
        self.reset()

        if fault_type == "none":
            return

        if joint_ids is not None:

            self.set_multi_joint_fault(
                fault_type=fault_type,
                joint_ids=joint_ids,
                severity=severity,
            )

        elif joint_id is not None:

            self.set_single_joint_fault(
                fault_type=fault_type,
                joint_id=joint_id,
                severity=severity,
            )

        elif leg_joints is not None:

            self.set_leg_fault(
                fault_type=fault_type,
                leg_joints=leg_joints,
                severity=severity,
            )

        else:

            raise ValueError(
                "A joint_id, joint_ids, or leg_joints "
                "must be provided for a fault."
            )

    # =============================================================
    # MULTI-JOINT FAULT
    # =============================================================

    def set_multi_joint_fault(
        self,
        fault_type,
        joint_ids,
        severity=1.0,
    ):

        if len(joint_ids) == 0:
            raise ValueError(
                "joint_ids cannot be empty"
            )

        for joint in joint_ids:

            if joint < 0 or joint >= self.num_actuators:
                raise ValueError(
                    f"Invalid joint ID: {joint}"
                )

        self.fault_type = fault_type
        self.fault_joint = None
        self.fault_leg = None
        self.multi_fault_joints = list(joint_ids)
        self.severity = severity

        # Physical actuator failure.
        if fault_type == "dead":

            self.robot.disable_actuators(
                self.multi_fault_joints
            )

    # =============================================================
    # SINGLE ACTUATOR FAULT
    # =============================================================

    def set_single_joint_fault(
        self,
        fault_type,
        joint_id,
        severity=1.0,
    ):

        if joint_id < 0 or joint_id >= self.num_actuators:
            raise ValueError(
                f"Invalid joint ID: {joint_id}"
            )

        self.fault_type = fault_type
        self.fault_joint = joint_id
        self.fault_leg = None
        self.multi_fault_joints = None
        self.severity = severity

        # A dead actuator is physically disabled.
        if fault_type == "dead":

            self.robot.disable_actuators(
                [joint_id]
            )

    # =============================================================
    # COMPLETE LEG FAILURE
    # =============================================================

    def set_leg_fault(
        self,
        fault_type,
        leg_joints,
        severity=1.0,
    ):
        """
        Configure a complete leg fault.
        """

        if len(leg_joints) != 3:
            raise ValueError(
                "A quadruped leg must contain exactly "
                "3 actuator IDs."
            )

        for joint in leg_joints:

            if joint < 0 or joint >= self.num_actuators:
                raise ValueError(
                    f"Invalid actuator ID: {joint}"
                )

        self.fault_type = fault_type
        self.fault_joint = None
        self.fault_leg = list(leg_joints)
        self.multi_fault_joints = None
        self.severity = severity

        # Complete physical leg failure.
        if fault_type == "leg_dead":

            self.robot.disable_actuators(
                self.fault_leg
            )

    # =============================================================
    # APPLY ACTION
    # =============================================================

    def apply(self, action):

        action = np.asarray(
            action,
            dtype=np.float32
        ).copy()

        # ---------------------------------------------------------
        # No fault
        # ---------------------------------------------------------

        if self.fault_type == "none":

            return action

        # ---------------------------------------------------------
        # Determine affected joints
        # ---------------------------------------------------------

        if self.multi_fault_joints is not None:

            affected_joints = self.multi_fault_joints

        elif self.fault_leg is not None:

            affected_joints = self.fault_leg

        elif self.fault_joint is not None:

            affected_joints = [
                self.fault_joint
            ]

        else:

            return action

        # =========================================================
        # WEAK ACTUATOR
        # =========================================================

        if self.fault_type == "weak":

            home = np.array(
                [
                    0.0, 1.04, -1.80,
                    0.0, 1.04, -1.80,
                    0.0, 1.04, -1.80,
                    0.0, 1.04, -1.80,
                ],
                dtype=np.float32,
            )

            gain = 1.0 - self.severity

            for joint in affected_joints:

                action[joint] = (
                    home[joint]
                    + gain
                    * (
                        action[joint]
                        - home[joint]
                    )
                )

        # =========================================================
        # DEAD / LEG DEAD
        # =========================================================

        elif self.fault_type in (
            "dead",
            "leg_dead",
        ):

            # IMPORTANT:
            #
            # Do NOT force the action to the home position.
            #
            # The physical MuJoCo actuator has already been
            # disabled through SpotRobot.disable_actuators().
            #
            # Therefore the policy action is allowed to pass
            # through, but the failed actuator cannot generate
            # its normal control torque.

            pass

        # =========================================================
        # NOISY ACTUATOR
        # =========================================================

        elif self.fault_type == "noisy":

            for joint in affected_joints:

                noise = np.random.normal(
                    loc=0.0,
                    scale=0.1,
                )

                action[joint] += noise

        # =========================================================
        # STUCK ACTUATOR
        # =========================================================

        elif self.fault_type == "stuck":

            for joint in affected_joints:

                action[joint] = self.stuck_value

        # =========================================================
        # UNKNOWN FAULT
        # =========================================================

        else:

            raise ValueError(
                f"Unknown fault type: "
                f"{self.fault_type}"
            )

        return action
