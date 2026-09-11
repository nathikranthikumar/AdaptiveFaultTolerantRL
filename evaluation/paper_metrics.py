"""
Paper evaluation metrics for fault-tolerant quadruped locomotion.
"""

import numpy as np


class PaperMetrics:

    def __init__(self):
        self.reset()

    def reset(self):

        self.reward = 0.0
        self.steps = 0

        self.start_x = None
        self.end_x = None

        self.fall = False

        self.simulation_dt = None

        # Velocity tracking
        self.velocity_errors = []

        # Contact consistency
        self.contact_history = []
        
        self.forward_velocities = []

    # ---------------------------------------------------------
    # Episode initialization
    # ---------------------------------------------------------

    def begin_episode(self, robot, command_manager=None):

        self.reset()

        self.start_x = float(robot.data.qpos[0])

        self.simulation_dt = float(
            robot.model.opt.timestep * 10
        )

        self.command_manager = command_manager

    # ---------------------------------------------------------
    # Contact detection
    # ---------------------------------------------------------

    def get_contact_count(self, robot):

        """
        Count distinct Spot feet contacting the ground.

        Spot foot geometries:
            FL = Front Left
            FR = Front Right
            HL = Hind Left
            HR = Hind Right

        Returns
        -------
        int
            Number of feet currently contacting the floor.
        """

        model = robot.model
        data = robot.data

        # -----------------------------------------------------
        # Identify Spot foot geometries
        # -----------------------------------------------------

        foot_geom_ids = set()

        for geom_id in range(model.ngeom):

            name = model.geom(geom_id).name

            if name in ("FL", "FR", "HL", "HR"):
                foot_geom_ids.add(geom_id)

        # -----------------------------------------------------
        # Identify floor geometry
        # -----------------------------------------------------

        floor_geom_ids = set()

        for geom_id in range(model.ngeom):

            name = model.geom(geom_id).name

            if name == "floor":
                floor_geom_ids.add(geom_id)

        # -----------------------------------------------------
        # Count distinct feet touching floor
        # -----------------------------------------------------

        contacting_feet = set()

        for i in range(data.ncon):

            contact = data.contact[i]

            geom1 = int(contact.geom1)
            geom2 = int(contact.geom2)

            # floor <-> foot
            if (
                geom1 in floor_geom_ids
                and geom2 in foot_geom_ids
            ):
                contacting_feet.add(geom2)

            elif (
                geom2 in floor_geom_ids
                and geom1 in foot_geom_ids
            ):
                contacting_feet.add(geom1)

        return len(contacting_feet)
    
    # ---------------------------------------------------------
    # Update
    # ---------------------------------------------------------

    def update(
        self,
        robot,
        reward,
        terminated,
        command_manager=None,
    ):

        self.reward += float(reward)

        self.steps += 1

        self.end_x = float(
            robot.data.qpos[0]
        )

        # -----------------------------------------------------
        # Fall detection
        # -----------------------------------------------------

        if terminated:
            self.fall = True

        # -----------------------------------------------------
        # Velocity tracking error
        # -----------------------------------------------------

        if command_manager is not None:

            try:

                commanded_velocity = float(
                    command_manager.command[0]
                )

                measured_velocity = float(
                    robot.get_base_body_velocity()[0]
                )
                self.forward_velocities.append(measured_velocity)
                
                velocity_error = abs(
                    commanded_velocity
                    - measured_velocity
                )

                self.velocity_errors.append(
                    velocity_error
                )

            except Exception:
                pass

        # -----------------------------------------------------
        # Contact history
        # -----------------------------------------------------

        contact_count = self.get_contact_count(
            robot
        )

        self.contact_history.append(
            contact_count
        )

    # ---------------------------------------------------------
    # Final episode metrics
    # ---------------------------------------------------------

    def results(self):

        if self.start_x is None:

            raise RuntimeError(
                "Episode was not initialized."
            )

        if self.end_x is None:

            self.end_x = self.start_x

    
        # ---------------------------------------------------------
        # Forward distance
        # ---------------------------------------------------------

        environment_dt = self.simulation_dt 
        duration = self.steps * environment_dt

        if len(self.forward_velocities) > 0:

            distance = float(
                np.sum(
                    np.asarray(self.forward_velocities, dtype=np.float32)
                    * environment_dt
                )  
            )

        else:

            distance = (
                self.end_x
                - self.start_x
            )
        if duration > 0.0:
            velocity = distance / duration
        else:
            velocity = 0.0
                
        if len(self.forward_velocities) > 0:

            distance = float(
                np.sum(
                    np.asarray(self.forward_velocities)
                    * self.simulation_dt
                )
            )

        else:

            distance = (
                self.end_x
                - self.start_x
            )
        #distance = (
        #    self.end_x
        #    - self.start_x
       # )

        # -----------------------------------------------------
        # Episode duration
        # -----------------------------------------------------

        environment_dt = self.simulation_dt 

        duration = (
            self.steps
            * environment_dt
        )
        
        # ---------------------------------------------------------
        # Forward distance
        # ---------------------------------------------------------

        if len(self.forward_velocities) > 0:

            distance = float(
                np.sum(
                    np.asarray(self.forward_velocities)
                    * environment_dt
                )
            )

        else:

            distance = (
                self.end_x
                - self.start_x
            )

        # -----------------------------------------------------
        # Average velocity
        # -----------------------------------------------------
        if duration > 0.0:

            velocity = (
                distance / duration
            )
        #if len(self.forward_velocities) > 0:
         #   velocity = float(np.mean(self.forward_velocities))
        else:
            velocity = 0.0

        # -----------------------------------------------------
        # Success
        # -----------------------------------------------------

        #success = 0 if self.fall else 1
        success = int(
            (not self.fall)
            and duration >= 8.0
            and velocity >= 0.10
        )
       
        # -----------------------------------------------------
        # Velocity tracking error
        # -----------------------------------------------------

        if len(self.velocity_errors) > 0:

            velocity_tracking_error = float(
                np.mean(
                    self.velocity_errors
                )
            )

        else:

            velocity_tracking_error = 0.0

        # -----------------------------------------------------
        # Contact consistency
        # -----------------------------------------------------

        if len(self.contact_history) > 0:

            # A step is considered contact-consistent
            # when at least two feet are simultaneously
            # in contact with the ground.
            consistent_steps = sum(
                count >= 2
                for count in self.contact_history
            )

            contact_consistency = (
                100.0
                * consistent_steps
                / len(self.contact_history)
            )

        else:

            contact_consistency = 0.0
            
        success = int(
            (not self.fall)
            and duration >= 8.0
            and velocity >= 0.10
        )    

        return {

            "reward": float(
                self.reward
            ),

            "steps": int(
                self.steps
            ),
            
            "episode_length": float(duration),

            "distance": float(
                distance
            ),

            "velocity": float(
                velocity
            ),

            "fall": int(
                self.fall
            ),

            "success": int(
                success
            ),

            "velocity_tracking_error": float(
                velocity_tracking_error
            ),

            "contact_consistency": float(
                contact_consistency
            ),
        }
