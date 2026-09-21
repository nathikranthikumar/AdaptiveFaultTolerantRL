"""
Final single-stage ablation training for AdaptiveFaultTolerantRL.

Purpose
-------
Train two ablations from the SAME V12 starting checkpoint so that the
additional 1,000,000 training timesteps are allocated to only one phase:

A) Stage-1-only:
   Complete-leg failure is active from episode reset for all training.
   Mid-episode failure is disabled.

B) Stage-2-only:
   Episodes start healthy.
   One complete leg failure is injected mid-episode.
   Failure time is randomized between 200 and 350 control steps.
   Reset-time three-leg pretraining is disabled.

Both ablations:
- start from the same V12 checkpoint
- use the same PPO implementation/settings as V14
- receive exactly 1,000,000 additional environment timesteps
- use command velocity = 0.20 m/s
- use seed 0 by default
- save to separate result folders
- preserve the original V12 checkpoint

Important scientific interpretation
-----------------------------------
These are schedule ablations, not independent from-scratch policies.
They isolate the contribution of concentrating the additional training
budget in either the reset-time complete-leg phase or the mid-episode
failure phase, using the same V12 starting policy.

Usage
-----
Dry-run / smoke test:

    python -m rl.train_ablation --mode stage1_only --timesteps 2048
    python -m rl.train_ablation --mode stage2_only --timesteps 2048

Final Stage-1-only:

    python -m rl.train_ablation --mode stage1_only --seed 0

Final Stage-2-only:

    python -m rl.train_ablation --mode stage2_only --seed 0

Expected outputs
----------------
Stage-1-only:
    results/ablation_stage1_only/seed_0/models/
    results/ablation_stage1_only/seed_0/checkpoints/
    results/ablation_stage1_only/seed_0/tensorboard/
    results/ablation_stage1_only/seed_0/ablation_config.txt

Stage-2-only:
    results/ablation_stage2_only/seed_0/models/
    results/ablation_stage2_only/seed_0/checkpoints/
    results/ablation_stage2_only/seed_0/tensorboard/
    results/ablation_stage2_only/seed_0/ablation_config.txt
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import CheckpointCallback
from stable_baselines3.common.monitor import Monitor

from environments.quadruped_env import QuadrupedEnv


# =============================================================================
# PROJECT ROOT
# =============================================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


# =============================================================================
# CONFIGURATION
# =============================================================================

V12_CHECKPOINT = (
    "results/adaptive_fault_tolerant_v12/seed_0/"
    "models/adaptive_fault_tolerant_v12_seed_0.zip"
)

TOTAL_TIMESTEPS = 1_000_000
COMMAND_VELOCITY = 0.20
CHECKPOINT_FREQ = 100_000

STAGE2_FAILURE_MIN = 200
STAGE2_FAILURE_MAX = 350


# =============================================================================
# PPO SETTINGS
# =============================================================================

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

POLICY_KWARGS = {
    "net_arch": {
        "pi": [128, 128],
        "vf": [128, 128],
    },
    "activation_fn": torch.nn.Tanh,
    "ortho_init": True,
}


# =============================================================================
# WRAPPER
# =============================================================================

class AblationEnvironment(Monitor):
    """
    Monitor wrapper that configures the requested ablation mode at reset.

    Stage 1:
        three_leg_pretrain=True
        enable_mid_episode_fault=False

    Stage 2:
        three_leg_pretrain=False
        enable_mid_episode_fault=True
        trigger randomized in [200, 350]
    """

    def __init__(
        self,
        env: QuadrupedEnv,
        mode: str,
    ):
        self.mode = mode

        super().__init__(env)

        # Require the current environment to expose the ablation controls
        # used by the V14 implementation.
        if not hasattr(self.env, "three_leg_pretrain"):
            raise AttributeError(
                "QuadrupedEnv does not expose 'three_leg_pretrain'. "
                "The current environment is not the expected V14-compatible "
                "version for this ablation."
            )

        if not hasattr(self.env, "enable_mid_episode_fault"):
            raise AttributeError(
                "QuadrupedEnv does not expose "
                "'enable_mid_episode_fault'. "
                "The current environment is not the expected V14-compatible "
                "version for this ablation."
            )

    def reset(self, **kwargs):
        """
        Reset the Monitor correctly while configuring the ablation
        mode BEFORE the underlying QuadrupedEnv reset.

        Stage 1:
            Complete-leg failure is active from reset.
            Mid-episode failure is disabled.

        Stage 2:
            Episode starts healthy.
            One complete-leg failure is injected mid-episode.
            Failure trigger is randomized between 200 and 350 steps.
        """

        # -----------------------------------------------------------------
        # CONFIGURE MODE BEFORE RESET
        # -----------------------------------------------------------------

        if self.mode == "stage1_only":

            self.env.three_leg_pretrain = True
            self.env.enable_mid_episode_fault = False

        elif self.mode == "stage2_only":

            self.env.three_leg_pretrain = False
            self.env.enable_mid_episode_fault = True

            # Let QuadrupedEnv select the failed leg internally.
            if hasattr(
                self.env,
                "forced_failure_leg",
            ):
                self.env.forced_failure_leg = None

        else:

            raise ValueError(
                f"Unknown ablation mode: {self.mode}"
            )

        # -----------------------------------------------------------------
        # IMPORTANT:
        # Call Monitor.reset(), NOT self.env.reset().
        # This keeps Monitor's internal reset state consistent with SB3.
        # -----------------------------------------------------------------

        obs, info = super().reset(**kwargs)

        # -----------------------------------------------------------------
        # STAGE 2 FAILURE TRIGGER
        # -----------------------------------------------------------------

        if self.mode == "stage2_only":

            trigger = int(
                self.env.np_random.integers(
                    STAGE2_FAILURE_MIN,
                    STAGE2_FAILURE_MAX + 1,
                )
            )

            self.env.failure_trigger_step = trigger

        return obs, info

# =============================================================================
# ENVIRONMENT FACTORY
# =============================================================================

def build_environment(mode: str) -> AblationEnvironment:
    """
    Build the ablation environment.

    The fixed forward command and all environment mechanics remain unchanged.
    Only the stage-specific fault schedule is changed.
    """

    env = QuadrupedEnv(
        randomize_faults=False,
    )

    env.command_manager.set_fixed_command(
        COMMAND_VELOCITY
    )

    # Prevent the ordinary random fault curriculum from changing the
    # experiment. The ablation wrapper controls fault scheduling.
    env.randomize_faults = False

    wrapped = AblationEnvironment(
        env,
        mode,
    )

    return wrapped


# =============================================================================
# CONFIGURATION REPORT
# =============================================================================

def write_config(
    path: Path,
    mode: str,
    seed: int,
    total_timesteps: int,
) -> None:

    with path.open(
        "w",
        encoding="utf-8",
    ) as f:

        f.write(
            "SINGLE-STAGE ABLATION CONFIGURATION\n"
        )
        f.write("=" * 80 + "\n\n")

        f.write(
            f"Mode                 : {mode}\n"
        )

        f.write(
            f"Starting checkpoint  : {V12_CHECKPOINT}\n"
        )

        f.write(
            f"Seed                 : {seed}\n"
        )

        f.write(
            f"Additional timesteps: "
            f"{total_timesteps:,}\n"
        )

        f.write(
            f"Command velocity     : "
            f"{COMMAND_VELOCITY:.3f} m/s\n"
        )

        f.write(
            "Initialization       : "
            "continued from V12 checkpoint\n"
        )

        f.write(
            "\nAblation schedule\n"
        )
        f.write(
            "-" * 80 + "\n"
        )

        if mode == "stage1_only":

            f.write(
                "Reset-time three-leg failure: ENABLED\n"
            )

            f.write(
                "Mid-episode failure         : DISABLED\n"
            )

            f.write(
                "Interpretation              : "
                "Stage-1-only\n"
            )

        else:

            f.write(
                "Reset-time three-leg failure: DISABLED\n"
            )

            f.write(
                "Mid-episode failure         : ENABLED\n"
            )

            f.write(
                f"Failure trigger range       : "
                f"{STAGE2_FAILURE_MIN}-"
                f"{STAGE2_FAILURE_MAX} control steps\n"
            )

            f.write(
                "Interpretation              : "
                "Stage-2-only\n"
            )

        f.write(
            "\nPPO configuration\n"
        )
        f.write(
            "-" * 80 + "\n"
        )

        for key, value in PPO_CONFIG.items():

            f.write(
                f"{key:<24}: {value}\n"
            )

        f.write(
            "\nPolicy network\n"
        )
        f.write(
            "-" * 80 + "\n"
        )

        f.write(
            "Policy                 : MlpPolicy\n"
        )

        f.write(
            "Actor hidden layers   : [128, 128]\n"
        )

        f.write(
            "Critic hidden layers  : [128, 128]\n"
        )

        f.write(
            "Activation             : Tanh\n"
        )

        f.write(
            "Orthogonal init        : True\n"
        )


# =============================================================================
# MAIN
# =============================================================================

def main() -> None:

    parser = argparse.ArgumentParser(
        description=(
            "Train a single-stage ablation from the V12 "
            "checkpoint."
        )
    )

    parser.add_argument(
        "--mode",
        choices=[
            "stage1_only",
            "stage2_only",
        ],
        required=True,
        help="Ablation mode.",
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="Random seed. Default: 0.",
    )

    parser.add_argument(
        "--timesteps",
        type=int,
        default=TOTAL_TIMESTEPS,
        help=(
            "Additional training timesteps. "
            f"Default: {TOTAL_TIMESTEPS:,}."
        ),
    )

    args = parser.parse_args()

    if args.timesteps <= 0:
        raise ValueError(
            "--timesteps must be greater than zero."
        )

    # =========================================================================
    # VERIFY V12 CHECKPOINT
    # =========================================================================

    checkpoint_path = Path(
        V12_CHECKPOINT
    )

    if not checkpoint_path.exists():

        raise FileNotFoundError(
            "\nV12 starting checkpoint was not found:\n"
            f"    {checkpoint_path}\n\n"
            "The ablation must start from the common V12 "
            "checkpoint so that Stage-1-only and Stage-2-only "
            "results are comparable with the V14 schedule."
        )

    # =========================================================================
    # OUTPUT PATHS
    # =========================================================================

    output_name = (
        "ablation_stage1_only"
        if args.mode == "stage1_only"
        else "ablation_stage2_only"
    )

    base_dir = (
        Path("results")
        / output_name
        / f"seed_{args.seed}"
    )

    model_dir = (
        base_dir / "models"
    )

    checkpoint_dir = (
        base_dir / "checkpoints"
    )

    tensorboard_dir = (
        base_dir / "tensorboard"
    )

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
        model_dir
        / f"{output_name}_seed_{args.seed}"
    )

    config_path = (
        base_dir
        / "ablation_config.txt"
    )

    # =========================================================================
    # PROTECT EXISTING FINAL RESULT
    # =========================================================================

    if final_model_path.with_suffix(
        ".zip"
    ).exists():

        raise FileExistsError(
            "\nA final ablation model already exists:\n"
            f"    {final_model_path}.zip\n\n"
            "This script will not overwrite an existing final "
            "ablation result. Use another seed or move the "
            "existing result."
        )

    # =========================================================================
    # CONFIG REPORT
    # =========================================================================

    write_config(
        path=config_path,
        mode=args.mode,
        seed=args.seed,
        total_timesteps=args.timesteps,
    )

    # =========================================================================
    # HEADER
    # =========================================================================

    print()
    print("=" * 90)
    print(
        "SINGLE-STAGE ABLATION TRAINING"
    )
    print("=" * 90)

    print(
        f"Mode                 : {args.mode}"
    )

    print(
        f"Starting checkpoint  : {V12_CHECKPOINT}"
    )

    print(
        f"Seed                 : {args.seed}"
    )

    print(
        f"Additional timesteps : "
        f"{args.timesteps:,}"
    )

    print(
        f"Command velocity     : "
        f"{COMMAND_VELOCITY:.3f} m/s"
    )

    print(
        "Device               : CPU"
    )

    print("=" * 90)

    # =========================================================================
    # BUILD ENV
    # =========================================================================

    train_env = build_environment(
        args.mode
    )

    # =========================================================================
    # LOAD V12
    # =========================================================================

    print()
    print(
        "Loading common V12 starting checkpoint..."
    )

    model = PPO.load(
        V12_CHECKPOINT,
        env=train_env,
        device=PPO_CONFIG["device"],
    )
    model.tensorboard_log = str(tensorboard_dir)

    # Verify that the loaded policy is compatible with the current
    # environment dimensions.
    print(
        f"Observation space: "
        f"{train_env.observation_space}"
    )

    print(
        f"Action space      : "
        f"{train_env.action_space}"
    )

    # =========================================================================
    # CHECKPOINT CALLBACK
    # =========================================================================

    checkpoint_callback = CheckpointCallback(
        save_freq=CHECKPOINT_FREQ,
        save_path=str(checkpoint_dir),
        name_prefix=output_name,
        save_replay_buffer=False,
        save_vecnormalize=False,
    )

    # =========================================================================
    # TRAIN
    # =========================================================================

    print()
    print("=" * 90)
    print(
        "STARTING ABLATION TRAINING"
    )
    print("=" * 90)

    print(
        "The V12 checkpoint is the common starting policy."
    )

    print(
        "Only the requested training stage is active."
    )

    print("=" * 90)

    try:

        model.learn(
            total_timesteps=args.timesteps,
            callback=checkpoint_callback,
            reset_num_timesteps=False,
            progress_bar=False,
        )

    except KeyboardInterrupt:

        print()
        print("=" * 90)
        print(
            "TRAINING INTERRUPTED"
        )
        print("=" * 90)

        print(
            "The latest checkpoint files remain in:"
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

    train_env.close()

    # =========================================================================
    # DONE
    # =========================================================================

    print()
    print("=" * 90)
    print(
        "ABLATION TRAINING COMPLETED"
    )
    print("=" * 90)

    print(
        f"Final model          : "
        f"{final_model_path}.zip"
    )

    print(
        f"Checkpoints          : "
        f"{checkpoint_dir}"
    )

    print(
        f"TensorBoard          : "
        f"{tensorboard_dir}"
    )

    print(
        f"Configuration        : "
        f"{config_path}"
    )

    print("=" * 90)


if __name__ == "__main__":
    main()
