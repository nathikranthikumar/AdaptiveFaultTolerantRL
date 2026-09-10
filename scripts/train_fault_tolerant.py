import argparse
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

TOTAL_TIMESTEPS = 1_000_000

parser = argparse.ArgumentParser()
parser.add_argument("--seed", type=int, default=0)
args = parser.parse_args()

SEED = args.seed

MODEL_DIR = f"results/adaptive_fault_tolerant/seed_{SEED}/models"
LOG_DIR = f"results/adaptive_fault_tolerant/seed_{SEED}/tensorboard"
EVAL_DIR = f"results/adaptive_fault_tolerant/seed_{SEED}/evaluation"

os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(LOG_DIR, exist_ok=True)
os.makedirs(EVAL_DIR, exist_ok=True)


# ============================================================
# Training Environment
# ============================================================
train_base_env = QuadrupedEnv(
    randomize_faults=False
)

train_base_env.reset(seed=SEED)

# ------------------------------------------------------------
# Adaptive mid-episode failure
# ------------------------------------------------------------
# Robot starts healthy and locomotes normally.
# A complete leg failure is introduced during the episode.
# ------------------------------------------------------------

train_base_env.enable_mid_episode_fault = True
train_base_env.failure_trigger_step = 250

train_env = Monitor(
    train_base_env
)


# ============================================================
# Evaluation Environment
# ============================================================

eval_env = Monitor(
    QuadrupedEnv(randomize_faults=False)
)


# ============================================================
# Callbacks
# ============================================================

checkpoint_callback = CheckpointCallback(
    save_freq=10_000,
    save_path=MODEL_DIR,
    name_prefix="fault_tolerant_ppo",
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
print("FAULT-TOLERANT PPO TRAINING")
print("=" * 70)

print(f"Total timesteps : {TOTAL_TIMESTEPS}")
print(f"Seed            : {SEED}")
print("Fault curriculum: ENABLED")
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
    f"fault_tolerant_seed_{SEED}"
)

model.save(final_model_path)


print("=" * 70)
print("FAULT-TOLERANT TRAINING COMPLETED")
print("=" * 70)

print("Final model saved to:")
print(final_model_path + ".zip")
