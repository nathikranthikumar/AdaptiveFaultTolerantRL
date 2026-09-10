import numpy as np

from stable_baselines3 import PPO

from environments.quadruped_env import QuadrupedEnv


# ============================================================
# CONFIGURATION
# ============================================================

MODEL_PATH = (
    "logs/fault_tolerant_ppo/"
    "fault_tolerant_ppo_final"
)

NUM_EPISODES = 10
MAX_STEPS = 1000

COMMAND_VELOCITY = 0.20


# ============================================================
# LEG DEFINITIONS
# ============================================================

LEGS = {
    "HEALTHY": None,

    "FRONT_LEFT": [0, 1, 2],

    "FRONT_RIGHT": [3, 4, 5],

    "REAR_LEFT": [6, 7, 8],

    "REAR_RIGHT": [9, 10, 11],
}


# ============================================================
# EVALUATION FUNCTION
# ============================================================

def evaluate_condition(name, leg_joints):

    print("\n" + "=" * 70)
    print(f"CONDITION: {name}")
    print("=" * 70)

    env = QuadrupedEnv(
        randomize_faults=False
    )

    env.command_manager.set_fixed_command(
        COMMAND_VELOCITY
    )

    model = PPO.load(
        MODEL_PATH,
        device="cpu"
    )

    rewards = []
    lengths = []
    distances = []
    velocities = []
    falls = []

    for episode in range(NUM_EPISODES):

        observation, info = env.reset()

        # ----------------------------------------------------
        # Configure fault AFTER reset
        # ----------------------------------------------------

        if leg_joints is None:

            env.set_fault(
                fault_type="none"
            )

        else:

            env.set_leg_fault(
                fault_type="leg_dead",
                leg_joints=leg_joints,
                severity=1.0
            )

        # ----------------------------------------------------
        # Reset robot state after fault configuration
        # ----------------------------------------------------

        # Fault configuration is applied during env.step().
        # The actuator gains will therefore be disabled before
        # the first physical simulation step.

        start_x = float(
            env.robot.data.qpos[0]
        )

        episode_reward = 0.0
        episode_length = 0

        terminated = False
        truncated = False

        for step in range(MAX_STEPS):

            action, _ = model.predict(
                observation,
                deterministic=True
            )

            observation, reward, terminated, truncated, info = env.step(
                action
            )

            episode_reward += float(reward)
            episode_length += 1

            if terminated or truncated:
                break

        end_x = float(
            env.robot.data.qpos[0]
        )

        distance = end_x - start_x

        mean_velocity = (
            distance /
            max(episode_length * env.robot.model.opt.timestep, 1e-8)
        )

        fell = bool(
            terminated and not truncated
        )

        rewards.append(episode_reward)
        lengths.append(episode_length)
        distances.append(distance)
        velocities.append(mean_velocity)
        falls.append(fell)

        print(
            f"Episode {episode + 1:2d}: "
            f"length={episode_length:4d} "
            f"reward={episode_reward:8.2f} "
            f"distance={distance:7.3f} m "
            f"velocity={mean_velocity:7.3f} m/s "
            f"fall={fell}"
        )

    env.close()

    # --------------------------------------------------------
    # Summary
    # --------------------------------------------------------

    print("\n" + "-" * 70)
    print(f"{name} SUMMARY")
    print("-" * 70)

    print(
        f"Mean reward       : "
        f"{np.mean(rewards):.3f}"
    )

    print(
        f"Mean episode len  : "
        f"{np.mean(lengths):.1f}"
    )

    print(
        f"Mean distance     : "
        f"{np.mean(distances):.3f} m"
    )

    print(
        f"Mean velocity     : "
        f"{np.mean(velocities):.3f} m/s"
    )

    print(
        f"Fall rate         : "
        f"{100.0 * np.mean(falls):.1f}%"
    )

    print(
        f"Survival rate     : "
        f"{100.0 * (1.0 - np.mean(falls)):.1f}%"
    )

    return {
        "condition": name,
        "reward": np.mean(rewards),
        "episode_length": np.mean(lengths),
        "distance": np.mean(distances),
        "velocity": np.mean(velocities),
        "fall_rate": 100.0 * np.mean(falls),
        "survival_rate": 100.0 * (1.0 - np.mean(falls)),
    }


# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":

    print("=" * 70)
    print("FAULT-TOLERANT PPO POLICY EVALUATION")
    print("=" * 70)

    print("\nModel:")
    print(MODEL_PATH)

    print("\nEpisodes per condition:")
    print(NUM_EPISODES)

    results = []

    for name, joints in LEGS.items():

        result = evaluate_condition(
            name,
            joints
        )

        results.append(result)

    # ========================================================
    # FINAL TABLE
    # ========================================================

    print("\n\n" + "=" * 90)
    print("FINAL FAULT-TOLERANT PPO RESULTS")
    print("=" * 90)

    print(
        f"{'Condition':<18}"
        f"{'Reward':>12}"
        f"{'Length':>12}"
        f"{'Distance':>12}"
        f"{'Velocity':>12}"
        f"{'Fall %':>10}"
    )

    print("-" * 90)

    for result in results:

        print(
            f"{result['condition']:<18}"
            f"{result['reward']:>12.2f}"
            f"{result['episode_length']:>12.1f}"
            f"{result['distance']:>12.3f}"
            f"{result['velocity']:>12.3f}"
            f"{result['fall_rate']:>10.1f}"
        )

    print("=" * 90)
