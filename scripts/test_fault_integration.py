from environments.quadruped_env import QuadrupedEnv


def print_actuator_state(env):

    print("\nActuator gain/bias state:")

    for i in range(12):

        gain = env.robot.model.actuator_gainprm[i, 0]
        bias = env.robot.model.actuator_biasprm[i, 1]

        print(
            f"{i:2d}: gain={gain:7.1f} "
            f"bias={bias:7.1f}"
        )


env = QuadrupedEnv(
    randomize_faults=False
)

print("=" * 70)
print("FAULT INTEGRATION TEST")
print("=" * 70)


# ============================================================
# TEST 1 — HEALTHY
# ============================================================

print("\nTEST 1: HEALTHY")

env.reset()

print_actuator_state(env)


# ============================================================
# TEST 2 — FRONT LEFT DEAD
# ============================================================

print("\nTEST 2: FRONT LEFT LEG DEAD")

env.set_leg_fault(
    fault_type="leg_dead",
    leg_joints=[0, 1, 2],
)

print_actuator_state(env)


# ============================================================
# TEST 3 — RESET
# ============================================================

print("\nTEST 3: RESET")

env.reset()

print_actuator_state(env)


# ============================================================
# TEST 4 — REAR RIGHT DEAD
# ============================================================

print("\nTEST 4: REAR RIGHT LEG DEAD")

env.set_leg_fault(
    fault_type="leg_dead",
    leg_joints=[9, 10, 11],
)

print_actuator_state(env)


# ============================================================
# TEST 5 — RESET AGAIN
# ============================================================

print("\nTEST 5: FINAL RESET")

env.reset()

print_actuator_state(env)


print("\n" + "=" * 70)
print("TEST COMPLETE")
print("=" * 70)
