"""
Matched-training nominal PPO baseline for the AdaptiveFaultTolerantRL paper.

Purpose
-------
Train a HEALTHY-ONLY PPO baseline from scratch using the same core PPO
configuration and approximately the same total training budget as the
final fault-tolerant V14 policy.

Important:
- No fault injection is enabled during training.
- A fixed forward command of 0.20 m/s is used.
- Training starts from randomly initialized PPO weights.
- PPO hyperparameters are explicitly specified to match V14.
- The final model is saved separately from the earlier 1M-step baseline.

Recommended execution
---------------------
    python -m rl.train_baseline_matched --seed 0

Outputs
-------
    results/baseline_ppo_matched/seed_0/models/
    results/baseline_ppo_matched/seed_0/checkpoints/
    results/baseline_ppo_matched/seed_0/tensorboard/
    results/baseline_ppo_matched/seed_0/baseline_config.txt
"""

import argparse
import os
from pathlib import Path

import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import CheckpointCallback
from stable_baselines3.common.monitor import Monitor

from environments.quadruped_env import QuadrupedEnv


# =============================================================================
# PAPER / EXPERIMENT CONFIGURATION
# =============================================================================

# V14 finished at approximately 8.0M total environment timesteps after
# continuing from the earlier pretrained policy. For a clean baseline
# comparison, the nominal policy is trained from scratch for the same
# approximately 8.0M-timestep budget.
TOTAL_TIMESTEPS = 8_000_000

COMMAND_VELOCITY = 0.20

# Save a checkpoint every 100k environment timesteps.
CHECKPOINT_FREQ = 100_000


# =============================================================================
# PPO CONFIGURATION
# =============================================================================
#
# These values are explicitly written here rather than relying on SB3
# defaults so the configuration is reproducible and directly auditable.
#

PPO_CONFIG = {
    "learning_rate": 1e-4,
    "n_steps": 2048,
    "batch_size": 64,
    "n_epochs": 10,
    "gamma": 0.99,
    "gae_lambda": 0.95,
    "clip_range": 0.20,
    "clip_range_vf": None,
    "normalize_advantage": True,
    "ent_coef": 0.001,
    "vf_coef": 0.5,
    "max_grad_norm": 0.5,
    "target_kl": 0.03,
    "use_sde": False,
    "sde_sample_freq": -1,
    "device": "cpu",
    "verbose": 1,
}


# =============================================================================
# POLICY NETWORK
# =============================================================================
#
# V14:
#   Actor:  observation -> 128 -> 128 -> 12
#   Critic: observation -> 128 -> 128 -> 1
#
# Explicit Tanh hidden activations are specified for reproducibility.
#

POLICY_KWARGS = {
    "net_arch": {
        "pi": [128, 128],
        "vf": [128, 128],
    },
    "activation_fn": torch.nn.Tanh,
    "ortho_init": True,
}


# =============================================================================
# HELPERS
# =============================================================================

def build_environment():
    """
    Create the healthy-only training environment.

    No fault randomization or mid-episode fault injection is enabled.
    """

    env = QuadrupedEnv(
        randomize_faults=False
    )

    # Keep training command identical to the controlled evaluation command.
    env.command_manager.set_fixed_command(
        COMMAND_VELOCITY
    )

    # Explicitly guarantee healthy operation.
    env.set_fault(
        fault_type="none"
    )

    # Disable any optional controlled-failure training mechanism if present
    # in the current environment implementation.
    if hasattr(env, "enable_mid_episode_fault"):
        env.enable_mid_episode_fault = False

    if hasattr(env, "three_leg_pretrain"):
        env.three_leg_pretrain = False

    if hasattr(env, "front_leg_pretrain"):
        env.front_leg_pretrain = False

    return Monitor(env)


def write_config_file(config_path, seed, timesteps):
    """
    Save a human-readable record of the exact training configuration.
    """

    with open(config_path, "w", encoding="utf-8") as f:
        f.write("MATCHED NOMINAL PPO BASELINE CONFIGURATION\n")
        f.write("=" * 70 + "\n\n")

        f.write("Experiment\n")
        f.write("-" * 70 + "\n")
        f.write("Training type       : Healthy-only PPO baseline\n")
        f.write("Initialization      : From scratch\n")
        f.write("Fault injection     : Disabled\n")
        f.write(f"Command velocity    : {COMMAND_VELOCITY:.3f} m/s\n")
        f.write(f"Training timesteps  : {timesteps:,}\n")
        f.write(f"Seed                : {seed}\n")
        f.write("Device              : CPU\n\n")

        f.write("PPO\n")
        f.write("-" * 70 + "\n")

        for key, value in PPO_CONFIG.items():
            f.write(f"{key:<22}: {value}\n")

        f.write("\nPolicy network\n")
        f.write("-" * 70 + "\n")
        f.write("Policy               : MlpPolicy\n")
        f.write("Actor hidden layers  : [128, 128]\n")
        f.write("Critic hidden layers : [128, 128]\n")
        f.write("Activation           : Tanh\n")
        f.write("Orthogonal init      : True\n")


# =============================================================================
# MAIN
# =============================================================================

def main():
    parser = argparse.ArgumentParser(
        description=(
            "Train a healthy-only PPO baseline from scratch using "
            "the matched V14 PPO configuration."
        )
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="Random seed. Default: 0",
    )

    parser.add_argument(
        "--timesteps",
        type=int,
        default=TOTAL_TIMESTEPS,
        help=(
            "Training timesteps. Default: "
            f"{TOTAL_TIMESTEPS:,}"
        ),
    )

    args = parser.parse_args()

    seed = args.seed
    total_timesteps = args.timesteps

    # =========================================================================
    # OUTPUT DIRECTORIES
    # =========================================================================

    base_dir = Path(
        "results"
    ) / "baseline_ppo_matched" / f"seed_{seed}"

    model_dir = base_dir / "models"
    checkpoint_dir = base_dir / "checkpoints"
    tensorboard_dir = base_dir / "tensorboard"

    model_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    checkpoint_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    tensorboard_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    final_model_path = (
        model_dir /
        f"baseline_ppo_matched_seed_{seed}"
    )

    config_path = (
        base_dir /
        "baseline_config.txt"
    )

    # =========================================================================
    # PROTECT AGAINST ACCIDENTAL OVERWRITE
    # =========================================================================

    if final_model_path.with_suffix(".zip").exists():

        raise FileExistsError(
            "\nA matched baseline model already exists:\n"
            f"    {final_model_path}.zip\n\n"
            "This script is intended to train from scratch.\n"
            "Choose a different --seed or move the existing result "
            "before starting another run."
        )

    # =========================================================================
    # SAVE EXACT CONFIGURATION
    # =========================================================================

    write_config_file(
        config_path=config_path,
        seed=seed,
        timesteps=total_timesteps,
    )

    # =========================================================================
    # BUILD ENVIRONMENT
    # =========================================================================

    print()
    print("=" * 80)
    print("MATCHED NOMINAL PPO BASELINE TRAINING")
    print("=" * 80)

    print(
        f"Seed                : {seed}"
    )

    print(
        f"Training timesteps  : {total_timesteps:,}"
    )

    print(
        f"Command velocity    : {COMMAND_VELOCITY:.3f} m/s"
    )

    print(
        "Fault injection     : DISABLED"
    )

    print(
        "Initialization      : FROM SCRATCH"
    )

    print(
        "Device              : CPU"
    )

    print(
        "Output directory    : "
        f"{base_dir}"
    )

    print("=" * 80)

    train_env = build_environment()

    # =========================================================================
    # ENVIRONMENT DIAGNOSTICS
    # =========================================================================

    print()
    print("Environment diagnostics")
    print("-" * 80)

    print(
        f"Observation space   : "
        f"{train_env.observation_space}"
    )

    print(
        f"Action space        : "
        f"{train_env.action_space}"
    )

    print(
        f"MuJoCo timestep     : "
        f"{train_env.env.robot.model.opt.timestep:.6f} s"
    )

    print(
        "Control steps / env step : 10"
    )

    print(
        f"Control timestep    : "
        f"{train_env.env.robot.model.opt.timestep * 10.0:.6f} s"
    )

    # =========================================================================
    # CHECKPOINT CALLBACK
    # =========================================================================

    checkpoint_callback = CheckpointCallback(
        save_freq=CHECKPOINT_FREQ,
        save_path=str(checkpoint_dir),
        name_prefix="baseline_ppo_matched",
        save_replay_buffer=False,
        save_vecnormalize=False,
    )

    # =========================================================================
    # PPO MODEL
    # =========================================================================

    model = PPO(
        policy="MlpPolicy",
        env=train_env,
        policy_kwargs=POLICY_KWARGS,

        learning_rate=PPO_CONFIG["learning_rate"],
        n_steps=PPO_CONFIG["n_steps"],
        batch_size=PPO_CONFIG["batch_size"],
        n_epochs=PPO_CONFIG["n_epochs"],
        gamma=PPO_CONFIG["gamma"],
        gae_lambda=PPO_CONFIG["gae_lambda"],
        clip_range=PPO_CONFIG["clip_range"],
        clip_range_vf=PPO_CONFIG["clip_range_vf"],
        normalize_advantage=PPO_CONFIG["normalize_advantage"],
        ent_coef=PPO_CONFIG["ent_coef"],
        vf_coef=PPO_CONFIG["vf_coef"],
        max_grad_norm=PPO_CONFIG["max_grad_norm"],
        target_kl=PPO_CONFIG["target_kl"],
        use_sde=PPO_CONFIG["use_sde"],
        sde_sample_freq=PPO_CONFIG["sde_sample_freq"],

        seed=seed,
        verbose=PPO_CONFIG["verbose"],
        device=PPO_CONFIG["device"],
        tensorboard_log=str(tensorboard_dir),
    )

    # =========================================================================
    # PRINT PPO CONFIGURATION
    # =========================================================================

    print()
    print("PPO configuration")
    print("-" * 80)

    for key, value in PPO_CONFIG.items():
        print(
            f"{key:<22}: {value}"
        )

    print()
    print("Policy configuration")
    print("-" * 80)
    print("Policy               : MlpPolicy")
    print("Actor hidden layers  : [128, 128]")
    print("Critic hidden layers : [128, 128]")
    print("Activation           : Tanh")
    print("Orthogonal init      : True")

    # =========================================================================
    # TRAIN
    # =========================================================================

    print()
    print("=" * 80)
    print("STARTING FROM-SCRATCH HEALTHY-ONLY TRAINING")
    print("=" * 80)

    try:

        model.learn(
            total_timesteps=total_timesteps,
            callback=checkpoint_callback,
            reset_num_timesteps=True,
            progress_bar=False,
        )

    except KeyboardInterrupt:

        print()
        print("=" * 80)
        print("TRAINING INTERRUPTED BY USER")
        print("=" * 80)
        print(
            "The latest checkpoints remain available in:"
        )
        print(
            f"    {checkpoint_dir}"
        )

        train_env.close()
        raise

    # =========================================================================
    # SAVE FINAL MODEL
    # =========================================================================

    model.save(
        str(final_model_path)
    )

    # =========================================================================
    # CLOSE ENVIRONMENT
    # =========================================================================

    train_env.close()

    # =========================================================================
    # FINAL OUTPUT
    # =========================================================================

    print()
    print("=" * 80)
    print("MATCHED BASELINE TRAINING COMPLETED")
    print("=" * 80)

    print(
        f"Final model          : "
        f"{final_model_path}.zip"
    )

    print(
        f"Checkpoints          : "
        f"{checkpoint_dir}"
    )

    print(
        f"TensorBoard logs     : "
        f"{tensorboard_dir}"
    )

    print(
        f"Configuration record : "
        f"{config_path}"
    )

    print("=" * 80)


if __name__ == "__main__":
    main()
