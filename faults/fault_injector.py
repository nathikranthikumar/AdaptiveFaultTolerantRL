"""
Structured actuator fault injection for fault-tolerant locomotion.
"""

import numpy as np


class FaultInjector:

    def __init__(self, num_actuators=12):

        self.num_actuators = num_actuators

        # Fault state
        self.fault_type = "none"
        self.fault_joint = None
        self.fault_leg = None

        # Fault parameters
        self.severity = 1.0
        self.stuck_value = 0.0

    # ---------------------------------------------------------
    # Reset
    # ---------------------------------------------------------

    def reset(self):

        self.fault_type = "none"
        self.fault_joint = None
        self.fault_leg = None

        self.severity = 1.0
        self.stuck_value = 0.0
        
    def configure(
        self,
        fault_type="none",
        joint_id=None,
        leg_joints=None,
        severity=1.0,):
        """
        Configure the current fault scenario.
        """

        self.reset()

        if fault_type == "none":
            return

        if joint_id is not None:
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

    # ---------------------------------------------------------
    # Single actuator fault
    # ---------------------------------------------------------

    def set_single_joint_fault(
        self,
        fault_type,
        joint_id,
        severity=1.0
    ):

        if joint_id < 0 or joint_id >= self.num_actuators:
            raise ValueError("Invalid joint ID")

        self.fault_type = fault_type
        self.fault_joint = joint_id
        self.fault_leg = None
        self.severity = severity

    # ---------------------------------------------------------
    # Complete leg failure
    # ---------------------------------------------------------

    def set_leg_fault(
        self,
        fault_type,
        leg_joints,
        severity=1.0
    ):

        self.fault_type = fault_type
        self.fault_joint = None
        self.fault_leg = list(leg_joints)
        self.severity = severity

    # ---------------------------------------------------------
    # Apply fault
    # ---------------------------------------------------------

    def apply(self, action):

        action = np.asarray(action, dtype=np.float32).copy()

        # No fault
        if self.fault_type == "none":
            return action

        # Determine affected joints
        if self.fault_leg is not None:
            affected_joints = self.fault_leg

        elif self.fault_joint is not None:
            affected_joints = [self.fault_joint]

        else:
            return action

        # -----------------------------------------------------
        # Weak actuator
        # -----------------------------------------------------

        if self.fault_type == "weak":

            for joint in affected_joints:
                action[joint] *= self.severity

        # -----------------------------------------------------
        # Dead actuator
        # -----------------------------------------------------

        elif self.fault_type == "dead":

            for joint in affected_joints:
                action[joint] = 0.0

        # -----------------------------------------------------
        # Noisy actuator
        # -----------------------------------------------------

        elif self.fault_type == "noisy":

            for joint in affected_joints:

                noise = np.random.normal(
                    loc=0.0,
                    scale=0.1
                )

                action[joint] += noise

        # -----------------------------------------------------
        # Stuck actuator
        # -----------------------------------------------------

        elif self.fault_type == "stuck":

            for joint in affected_joints:
                action[joint] = self.stuck_value

        else:

            raise ValueError(
                f"Unknown fault type: {self.fault_type}"
            )

        return np.clip(action, -1.0, 1.0)
