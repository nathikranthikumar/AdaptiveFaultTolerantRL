import os
import sys

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)
from environments.quadruped_env import QuadrupedEnv


LEGS = {
    "FRONT_LEFT": 0,
    "FRONT_RIGHT": 1,
    "REAR_LEFT": 2,
    "REAR_RIGHT": 3,
}


for name, leg_index in LEGS.items():

    print("\n" + "=" * 60)
    print(f"TESTING {name}")
    print("=" * 60)

    env = QuadrupedEnv(randomize_faults=False)

    env.enable_mid_episode_fault = True

    env.forced_failure_leg = leg_index

    env.reset()
    env.failure_trigger_step = 250
    print("Initial fault:", env.fault_injector.fault_type)

    for step in range(252):

        action = env.action_space.sample()

        obs, reward, terminated, truncated, info = env.step(action)

        if step in (248, 249, 250, 251):

            gains = env.robot.model.actuator_gainprm[:, 0]

            print(
                f"step={step + 1:3d} "
                f"trigger={env.failure_trigger_step} "
                f"fault={env.fault_injector.fault_type} "
                f"leg={env.failure_leg}"

            )

            print("gains:", gains)

        if terminated or truncated:
            print(
                "Episode ended at step",
                step + 1
            )
            break

    env.robot.restore_all_actuators()
    env.close()
