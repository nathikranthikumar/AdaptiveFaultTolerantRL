from environments.quadruped_env import QuadrupedEnv

env = QuadrupedEnv()

obs, info = env.reset()

print("=" * 60)
print("Observation Manager V2")
print("=" * 60)

print("Observation Shape:", obs.shape)

print("\nObservation Vector:\n")

print(obs)
