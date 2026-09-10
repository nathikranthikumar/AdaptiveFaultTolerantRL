import argparse
import os

from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import (
    CheckpointCallback,
    EvalCallback,
)
from stable_baselines3.common.monitor import Monitor
import os
import sys

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from environments.quadruped_env import QuadrupedEnv


TOTAL_TIMESTEPS = 2_000_000

parser = argparse.ArgumentParser()
parser.add_argument("--seed", type=int, default=0)
args = parser.parse_args()

SEED = args.seed


MODEL_DIR = (
    f"results/adaptive_fault_tolerant_v5/"
    f"seed_{SEED}/models"
)

LOG_DIR = (
    f"results/adaptive_fault_tolerant_v5/"
    f"seed_{SEED}/tensorboard"
)

EVAL_DIR = (
    f"results/adaptive_fault_tolerant_v5/"
    f"seed_{SEED}/evaluation"
)

os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(LOG_DIR, exist_ok=True)
os.makedirs(EVAL_DIR, exist_ok=True)


print("=" * 75)
print("ADAPTIVE FAULT-TOLERANT PPO V5")
print("=" * 75)

print(f"Seed              : {SEED}")
print(f"Timesteps         : {TOTAL_TIMESTEPS}")
print("Initial condition : HEALTHY")
print("Failure timing    : RANDOM 150-350 steps")
print("Failure mode      : COMPLETE LEG FAILURE")
print("FL probability    : 35%")
print("FR probability    : 35%")
print("RL probability    : 15%")
print("RR probability    : 15%")
print("Reward            : STABILITY-PRIORITIZED")
print("Device            : CPU")
print("=" * 75)


# ============================================================
# TRAINING ENVIRONMENT
# ============================================================

train_base_env = QuadrupedEnv(
    randomize_faults=False
)

train_base_env.enable_mid_episode_fault = True
train_base_env.forced_failure_leg = None

train_env = Monitor(
    train_base_env,
    LOG_DIR
)


# ============================================================
# EVALUATION ENVIRONMENT
# ============================================================

eval_base_env = QuadrupedEnv(
    randomize_faults=False
)

eval_base_env.enable_mid_episode_fault = False

eval_env = Monitor(
    eval_base_env,
    EVAL_DIR
)


# ============================================================
# CALLBACKS
# ============================================================

checkpoint_callback = CheckpointCallback(
    save_freq=100_000,
    save_path=MODEL_DIR,
    name_prefix="adaptive_fault_tolerant_v5",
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
    target_kl=0.03,
    seed=SEED,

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
# TRAINING
# ============================================================

print("\nStarting V5 training...")
print("=" * 75)

model.learn(
    total_timesteps=TOTAL_TIMESTEPS,
    callback=[
        checkpoint_callback,
        eval_callback,
    ],
)


# ============================================================
# SAVE FINAL MODEL
# ============================================================

final_model_path = os.path.join(
    MODEL_DIR,
    "adaptive_fault_tolerant_v5_seed_0"
)

model.save(final_model_path)


print("\n" + "=" * 75)
print("ADAPTIVE FAULT-TOLERANT PPO V5 COMPLETED")
print("=" * 75)

print("Final model:")
print(final_model_path + ".zip")

train_env.close()
eval_env.close()
