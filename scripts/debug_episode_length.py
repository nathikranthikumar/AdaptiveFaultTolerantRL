from environments.quadruped_env import QuadrupedEnv


env = QuadrupedEnv(
    randomize_faults=False
)

env.command_manager.set_fixed_command(0.5)

obs, info = env.reset()

print("Initial observation shape:", obs.shape)
print("Initial fault:", env.fault_injector.fault_type)

for step in range(1100):

    action = env.action_space.sample()

    obs, reward, terminated, truncated, info = env.step(action)

    if step < 30 or terminated or truncated:

        print(
            f"step={step+1:4d} "
            f"reward={reward:8.3f} "
            f"terminated={terminated} "
            f"truncated={truncated} "
            f"manager_step={env.termination_manager.current_step} "
            f"height={env.robot.data.qpos[2]:.4f}"
        )

    if terminated or truncated:

        print("\nEPISODE ENDED")
        print("Environment step:", step + 1)
        print("Manager step:", env.termination_manager.current_step)
        print("Terminated:", terminated)
        print("Truncated:", truncated)

        break

env.close()
