import numpy as np

from faults.fault_injector import FaultInjector


print("=" * 60)
print("FAULT INJECTOR TEST")
print("=" * 60)

action = np.ones(12, dtype=np.float32)

print("\nOriginal action:")
print(action)

injector = FaultInjector()

# ---------------------------------------------------------
# Healthy
# ---------------------------------------------------------

injector.reset()

healthy = injector.apply(action)

print("\nHealthy:")
print(healthy)

# ---------------------------------------------------------
# Weak actuator
# ---------------------------------------------------------

injector.reset()

injector.set_single_joint_fault(
    fault_type="weak",
    joint_id=0,
    severity=0.2
)

weak = injector.apply(action)

print("\nWeak actuator - Joint 0:")
print(weak)

# ---------------------------------------------------------
# Dead actuator
# ---------------------------------------------------------

injector.reset()

injector.set_single_joint_fault(
    fault_type="dead",
    joint_id=0
)

dead = injector.apply(action)

print("\nDead actuator - Joint 0:")
print(dead)

# ---------------------------------------------------------
# Noisy actuator
# ---------------------------------------------------------

injector.reset()

injector.set_single_joint_fault(
    fault_type="noisy",
    joint_id=0
)

noisy = injector.apply(action)

print("\nNoisy actuator - Joint 0:")
print(noisy)

# ---------------------------------------------------------
# Stuck actuator
# ---------------------------------------------------------

injector.reset()

injector.set_single_joint_fault(
    fault_type="stuck",
    joint_id=0
)

stuck = injector.apply(action)

print("\nStuck actuator - Joint 0:")
print(stuck)

# ---------------------------------------------------------
# Complete leg failure
# ---------------------------------------------------------

injector.reset()

injector.set_leg_fault(
    fault_type="dead",
    leg_joints=[0, 1, 2]
)

leg_failure = injector.apply(action)

print("\nComplete FL leg failure:")
print(leg_failure)

print("\nFault injector test completed successfully.")
