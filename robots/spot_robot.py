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

        self.model = mujoco.MjModel.from_xml_path(str(model_path))
        self.data = mujoco.MjData(self.model)

        super().__init__(self.model, self.data)

    def reset(self):
        mujoco.mj_resetData(self.model, self.data)

    def step(self):
        mujoco.mj_step(self.model, self.data)

    def apply_action(self, action):
        self.data.ctrl[:] = action

    def get_observation(self):
        return {
            "qpos": self.data.qpos.copy(),
            "qvel": self.data.qvel.copy(),
        }
        
    def get_joint_positions(self):
        """
        Returns the 12 actuated joint positions.
        """
        return self.data.qpos[7:].copy()


    def get_joint_velocities(self):
        """
        Returns the 12 actuated joint velocities.
        """
        return self.data.qvel[6:].copy()


    def get_base_orientation(self):
        """
        Returns base orientation quaternion.
        """
        return self.data.qpos[3:7].copy()


    def get_base_linear_velocity(self):
        """
        Returns base linear velocity.
        """
        return self.data.qvel[0:3].copy()
        
    def get_base_body_velocity(self):
        """
        Returns base linear velocity expressed in the robot body frame.

        The first component corresponds to the robot's forward velocity.
        """
        world_velocity = self.data.qvel[0:3].copy()

        # Body orientation matrix in world coordinates
        rotation = self.data.xmat[1].reshape(3, 3)

        # Convert world-frame velocity to body-frame velocity
        body_velocity = rotation.T @ world_velocity

        return body_velocity    
        

    def get_base_angular_velocity(self):
        """
        Returns base angular velocity.
        """
        return self.data.qvel[3:6].copy()    
