"""
Robot-wide constants for the Boston Dynamics Spot model.
"""

# Number of actuated joints
NUM_ACTUATORS = 12

# Number of legs
NUM_LEGS = 4

# Degrees of freedom per leg
DOF_PER_LEG = 3

# Observation dimensions (Version 1)
QPOS_DIM = 19
QVEL_DIM = 18
OBSERVATION_DIM = QPOS_DIM + QVEL_DIM

# Simulation
CONTROL_FREQUENCY = 50        # Hz (initial)
SIMULATION_TIMESTEP = 0.002   # seconds

# Robot dimensions
ROBOT_NAME = "Boston Dynamics Spot"
