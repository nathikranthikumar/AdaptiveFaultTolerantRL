from stable_baselines3 import PPO

from environments.quadruped_env import QuadrupedEnv


print("=" * 60)
print("PPO ENVIRONMENT TEST")
print("=" * 60)

env = QuadrupedEnv()

model = PPO(
    policy="MlpPolicy",
    env=env,
    verbose=1,
    n_steps=256,
    batch_size=64,
    learning_rate=3e-4,
    gamma=0.99,
    gae_lambda=0.95,
    ent_coef=0.0,
    device="cpu",
)

print("\nPPO model created successfully.")

model.learn(total_timesteps=1024)

print("\nPPO smoke test completed successfully.")
