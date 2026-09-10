import numpy as np

from environments.quadruped_env import QuadrupedEnv


env = QuadrupedEnv(randomize_faults=False)

print("=" * 70)
print("HEALTHY LOCOMOTION VALIDATION")
print("=" * 70)

obs, info = env.reset()

# Confirm all actuators are healthy
gains = [
    env.robot.model.actuator_gainprm[i, 0]
    for i in range(12)
]

print("\nActuator gains:")
for i, gain in enumerate(gains):
    print(f"{i:2d}: gain={gain:7.1f}")

assert np.allclose(gains, 500.0)

print("\n✓ All 12 actuators active")

print("\nInitial state:")
print("  height =", env.robot.data.qpos[2])
print("  observation shape =", obs.shape)

assert obs.shape == (49,)

# ---------------------------------------------------------
# Run with home-position action
# ---------------------------------------------------------

action = np.zeros(12, dtype=np.float32)

print("\nRunning healthy simulation...")

max_steps = 500

for step in range(max_steps):

    obs, reward, terminated, truncated, info = env.step(action)

    if step % 50 == 0:

        height = env.robot.data.qpos[2]

        velocity = env.robot.get_base_body_velocity()[0]

        print(
            f"step={step:3d} "
            f"height={height:.3f} "
            f"vx={velocity:.3f} "
            f"reward={reward:.3f}"
        )

    if terminated or truncated:

        print(
            f"\n[TERMINATED] "
            f"episode ended at step {step}"
        )

        break

# ---------------------------------------------------------
# Final state
# ---------------------------------------------------------

height = env.robot.data.qpos[2]
velocity = env.robot.get_base_body_velocity()[0]

print("\n" + "=" * 70)
print("FINAL HEALTHY STATE")
print("=" * 70)

print(f"Final height   : {height:.4f}")
print(f"Final velocity : {velocity:.4f}")

assert np.all(np.isfinite(obs))
assert np.isfinite(height)
assert np.isfinite(velocity)

print("\n✓ Observation contains finite values")
print("✓ Robot state contains finite values")
print("✓ Healthy environment runs without numerical failure")

env.close()

print("\n" + "=" * 70)
print("HEALTHY ENVIRONMENT TEST PASSED")
print("=" * 70)
