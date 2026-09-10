import numpy as np
import mujoco

from environments.quadruped_env import QuadrupedEnv


def print_actuator_state(env, title):

    print("\n" + "=" * 70)
    print(title)
    print("=" * 70)

    for i in range(12):
        gain = env.robot.model.actuator_gainprm[i, 0]
        bias = env.robot.model.actuator_biasprm[i, 1]

        print(
            f"{i:2d}: "
            f"gain={gain:7.1f} "
            f"bias={bias:7.1f}"
        )


env = QuadrupedEnv(randomize_faults=False)

# ---------------------------------------------------------
# RESET
# ---------------------------------------------------------

obs, info = env.reset()

print_actuator_state(
    env,
    "INITIAL HEALTHY STATE"
)

# ---------------------------------------------------------
# APPLY FRONT-LEFT LEG FAILURE
# ---------------------------------------------------------

FL_LEG = [0, 1, 2]

env.set_leg_fault(
    fault_type="leg_dead",
    leg_joints=FL_LEG,
    severity=1.0,
)

# Apply the physical actuator fault
env.robot.disable_actuators(FL_LEG)

print_actuator_state(
    env,
    "FRONT LEFT LEG DEAD"
)

# ---------------------------------------------------------
# SIMULATION
# ---------------------------------------------------------

action = np.zeros(12, dtype=np.float32)

print("\nRunning simulation...")

for step in range(100):

    obs, reward, terminated, truncated, info = env.step(action)

    if step % 20 == 0:

        qpos = env.robot.data.qpos[7:]

        print(
            f"step={step:3d} "
            f"joint_positions={np.round(qpos, 3)}"
        )

    if terminated or truncated:

        print(
            f"\nEpisode terminated at step {step}"
        )

        break

# ---------------------------------------------------------
# VERIFY FAULT DID NOT DISAPPEAR
# ---------------------------------------------------------

print_actuator_state(
    env,
    "AFTER SIMULATION"
)

print("\nTest completed.")
