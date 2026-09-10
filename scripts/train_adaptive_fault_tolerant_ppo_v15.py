import argparse
import os
import sys

from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import CheckpointCallback, EvalCallback
from stable_baselines3.common.logger import configure
from stable_baselines3.common.monitor import Monitor

PROJECT_ROOT = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from environments.quadruped_env import QuadrupedEnv


# ============================================================
# ARGUMENTS
# ============================================================

parser = argparse.ArgumentParser()
parser.add_argument("--seed", type=int, default=0)
args = parser.parse_args()

SEED = args.seed


# ============================================================
# TIMESTEPS
# ============================================================

STAGE1_TIMESTEPS = 400_000
STAGE2_TIMESTEPS = 600_000
TOTAL_TIMESTEPS = STAGE1_TIMESTEPS + STAGE2_TIMESTEPS


# ============================================================
# DIRECTORIES
# ============================================================

RESULT_DIR = (
    f"results/adaptive_fault_tolerant_v15/"
    f"seed_{SEED}"
)

MODEL_DIR = os.path.join(
    RESULT_DIR,
    "models"
)

LOG_DIR = os.path.join(
    RESULT_DIR,
    "tensorboard"
)

EVAL_DIR = os.path.join(
    RESULT_DIR,
    "evaluation"
)

os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(LOG_DIR, exist_ok=True)
os.makedirs(EVAL_DIR, exist_ok=True)


# ============================================================
# HEADER
# ============================================================

print("=" * 75)
print("ADAPTIVE FAULT-TOLERANT PPO V15")
print("=" * 75)

print(f"Seed                    : {SEED}")
print(f"Stage 1 timesteps       : {STAGE1_TIMESTEPS}")
print(f"Stage 2 timesteps       : {STAGE2_TIMESTEPS}")
print(f"Total additional steps  : {TOTAL_TIMESTEPS}")
print("Stage 1                 : THREE-LEG PRETRAINING")
print("Stage 2                 : MID-EPISODE FAILURE TRAINING")
print("Failure timing Stage 2  : RANDOM 200-350 steps")
print("Failure mode             : COMPLETE LEG FAILURE")
print("Leg sampling             : 25% each")
print("Device                   : CPU")
print("=" * 75)


# ============================================================
# TRAINING ENVIRONMENT
# ============================================================

env = QuadrupedEnv(
    randomize_faults=True,
    front_leg_pretrain=True,
    three_leg_pretrain=True,
)


# ============================================================
# EVALUATION ENVIRONMENT
# ============================================================

eval_base_env = QuadrupedEnv(
    randomize_faults=False,
    three_leg_pretrain=False,
)

eval_base_env.enable_mid_episode_fault = False

eval_env = Monitor(
    eval_base_env,
    EVAL_DIR,
)


# ============================================================
# CALLBACKS
# ============================================================

checkpoint_callback = CheckpointCallback(
    save_freq=100_000,
    save_path=MODEL_DIR,
    name_prefix="adaptive_fault_tolerant_v15",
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
# LOAD V14
# ============================================================

V14_MODEL_PATH = (
    "results/adaptive_fault_tolerant_v14/"
    "seed_0/models/"
    "adaptive_fault_tolerant_v14_seed_0.zip"
)

print("\nLoading V14 checkpoint...")
print(V14_MODEL_PATH)

model = PPO.load(
    V14_MODEL_PATH,
    env=env,
    device="cpu",
)


# ============================================================
# LOGGER
# ============================================================

logger = configure(
    LOG_DIR,
    ["stdout", "tensorboard"],
)

model.set_logger(logger)


# ============================================================
# STAGE 1
# ============================================================

print("\n")
print("=" * 75)
print("STAGE 1: THREE-LEG PRETRAINING")
print("=" * 75)

print("three_leg_pretrain =", env.three_leg_pretrain)

model.learn(
    total_timesteps=STAGE1_TIMESTEPS,
    reset_num_timesteps=False,
    callback=[
        checkpoint_callback,
        eval_callback,
    ],
)


# ============================================================
# SAVE STAGE 1 CHECKPOINT
# ============================================================

stage1_path = os.path.join(
    MODEL_DIR,
    f"adaptive_fault_tolerant_v15_stage1_seed_{SEED}"
)

model.save(stage1_path)

print("\nStage 1 completed.")
print(f"Stage 1 model: {stage1_path}.zip")


# ============================================================
# STAGE 2
# ============================================================

print("\n")
print("=" * 75)
print("STAGE 2: MID-EPISODE FAILURE TRAINING")
print("=" * 75)

# IMPORTANT:
# Stage 2 starts healthy and injects the complete leg failure
# during the episode at a random step from 200 to 350.
env.front_leg_pretrain = False
env.three_leg_pretrain = False

print("three_leg_pretrain =", env.three_leg_pretrain)
print("failure timing      = random 200-350 steps")
print("failure distribution = 25% per leg")


model.learn(
    total_timesteps=STAGE2_TIMESTEPS,
    reset_num_timesteps=False,
    callback=[
        checkpoint_callback,
        eval_callback,
    ],
)


# ============================================================
# FINAL MODEL
# ============================================================

final_model_path = os.path.join(
    MODEL_DIR,
    f"adaptive_fault_tolerant_v15_seed_{SEED}"
)

model.save(final_model_path)


# ============================================================
# COMPLETION
# ============================================================

print("\n")
print("=" * 75)
print("ADAPTIVE FAULT-TOLERANT PPO V15 COMPLETED")
print("=" * 75)

print(f"Stage 1 steps : {STAGE1_TIMESTEPS}")
print(f"Stage 2 steps : {STAGE2_TIMESTEPS}")
print(f"Total steps   : {TOTAL_TIMESTEPS}")

print("\nFinal model:")
print(final_model_path + ".zip")


# ============================================================
# CLOSE
# ============================================================

eval_env.close()

if hasattr(env, "close"):
    env.close()
