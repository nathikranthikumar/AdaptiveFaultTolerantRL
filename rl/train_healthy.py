import os

from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import (
    CheckpointCallback,
    EvalCallback,
)
from stable_baselines3.common.monitor import Monitor

from environments.quadruped_env import QuadrupedEnv


# ============================================================
# Configuration
# ============================================================

TOTAL_TIMESTEPS = 100_000

SEED = 42

MODEL_DIR = "results/healthy/models"
LOG_DIR = "results/healthy/tensorboard"
EVAL_DIR = "results/healthy/evaluation"


os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(LOG_DIR, exist_ok=True)
os.makedirs(EVAL_DIR, exist_ok=True)


# ============================================================
# Training Environment
# ============================================================

train_env = Monitor(
    QuadrupedEnv()
)


# ============================================================
# Evaluation Environment
# ============================================================

eval_env = Monitor(
    QuadrupedEnv()
)


# ============================================================
# Callbacks
# ============================================================

checkpoint_callback = CheckpointCallback(
    save_freq=10_000,
    save_path=MODEL_DIR,
    name_prefix="healthy_ppo",
)


eval_callback = EvalCallback(
    eval_env,
    best_model_save_path=EVAL_DIR,
    log_path=EVAL_DIR,
    eval_freq=10_000,
    deterministic=True,
    render=False,
)


# ============================================================
# PPO
# ============================================================

model = PPO(
    policy="MlpPolicy",
    env=train_env,

    learning_rate=3e-4,

    n_steps=2048,

    batch_size=64,

    n_epochs=10,

    gamma=0.99,

    gae_lambda=0.95,

    clip_range=0.2,

    ent_coef=0.0,

    vf_coef=0.5,

    max_grad_norm=0.5,

    seed=SEED,

    verbose=1,

    tensorboard_log=LOG_DIR,

    device="cpu",
)


# ============================================================
# Training
# ============================================================

print("=" * 70)
print("HEALTHY PPO TRAINING")
print("=" * 70)

print(f"Total timesteps : {TOTAL_TIMESTEPS}")
print(f"Seed            : {SEED}")
print("Device          : CPU")
print("=" * 70)


model.learn(
    total_timesteps=TOTAL_TIMESTEPS,
    callback=[
        checkpoint_callback,
        eval_callback,
    ],
)


# ============================================================
# Save Final Model
# ============================================================

final_model_path = os.path.join(
    MODEL_DIR,
    "healthy_final"
)

model.save(final_model_path)

print("=" * 70)
print("HEALTHY TRAINING COMPLETED")
print("=" * 70)
print(f"Final model saved to:")
print(final_model_path + ".zip")
