from stable_baselines3.common.env_checker import check_env

from environments.quadruped_env import QuadrupedEnv


env = QuadrupedEnv()

print("=" * 60)
print("Checking Gymnasium Environment")
print("=" * 60)

check_env(env)

print("\nEnvironment is SB3 compatible!")
