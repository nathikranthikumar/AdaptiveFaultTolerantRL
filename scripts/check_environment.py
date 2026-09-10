from stable_baselines3.common.env_checker import check_env
from environments.quadruped_env import QuadrupedEnv

print("=" * 70)
print("CHECKING QUADRUPED ENVIRONMENT")
print("=" * 70)

env = QuadrupedEnv(randomize_faults=False)

check_env(
    env,
    warn=True,
    skip_render_check=True,
)

env.close()

print("=" * 70)
print("ENVIRONMENT CHECK COMPLETED")
print("=" * 70)
