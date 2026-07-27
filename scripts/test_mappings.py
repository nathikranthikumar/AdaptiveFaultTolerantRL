from utils.leg_mapping import LEGS
from utils.joint_mapping import JOINT_NAMES

print("=" * 50)
print("LEG MAPPINGS")
print("=" * 50)

for leg, joints in LEGS.items():
    print(f"{leg}: {joints}")

print("\nJoint Names")

for i, name in enumerate(JOINT_NAMES):
    print(f"{i:2d}: {name}")
