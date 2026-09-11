import os

from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.callbacks import CheckpointCallback

from environments.quadruped_env import QuadrupedEnv


# ============================================================
# CONFIGURATION
# ============================================================

TOTAL_TIMESTEPS = 1_000_000

LOG_DIR = "logs/fault_tolerant_ppo"
CHECKPOINT_DIR = "logs/fault_tolerant_ppo/checkpoints"

os.makedirs(LOG_DIR, exist_ok=True)
os.makedirs(CHECKPOINT_DIR, exist_ok=True)


# ============================================================
# ENVIRONMENT
# ============================================================

print("=" * 70)
print("FAULT-TOLERANT PPO TRAINING")
print("=" * 70)

print("\nCreating fault-randomized environment...")

env = QuadrupedEnv(
    randomize_faults=True
)

env.command_manager.set_fixed_command(0.20)

env = Monitor(
    env,
    LOG_DIR
)

print("Observation space:", env.observation_space)
print("Action space      :", env.action_space)


# ============================================================
# CHECKPOINT CALLBACK
# ============================================================

checkpoint_callback = CheckpointCallback(
    save_freq=100_000,
    save_path=CHECKPOINT_DIR,
    name_prefix="fault_tolerant_ppo",
)


# ============================================================
# PPO
# ============================================================

print("\nCreating PPO model...")

model = PPO(
    policy="MlpPolicy",
    env=env,

    learning_rate=1e-4,

    n_steps=2048,
    batch_size=64,

    n_epochs=10,

    gamma=0.99,
    gae_lambda=0.95,

    clip_range=0.2,

    ent_coef=0.001,
    vf_coef=0.5,

    max_grad_norm=0.5,

    policy_kwargs=dict(
        net_arch=dict(
            pi=[128, 128],
            vf=[128, 128],
        )
    ),

    verbose=1,

    tensorboard_log=LOG_DIR,

    device="cpu",
)


# ============================================================
# TRAIN
# ============================================================

print("\nStarting fault-tolerant training...")
print("Total timesteps:", TOTAL_TIMESTEPS)
print("=" * 70)

model.learn(
    total_timesteps=TOTAL_TIMESTEPS,
    callback=checkpoint_callback,
    progress_bar=True,
)


# ============================================================
# SAVE FINAL MODEL
# ============================================================

final_path = os.path.join(
    LOG_DIR,
    "fault_tolerant_ppo_final"
)

model.save(final_path)


print("\n" + "=" * 70)
print("FAULT-TOLERANT PPO TRAINING COMPLETE")
print("=" * 70)

print("Final model:")
print(final_path)

env.close()
