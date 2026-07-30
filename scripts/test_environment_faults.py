import numpy as np

from environments.quadruped_env import QuadrupedEnv

env = QuadrupedEnv()

action = np.ones(12, dtype=np.float32)

tests = [
    ("Healthy", {}),
    ("Weak Joint", dict(fault_type="weak", joint_id=0, severity=0.2)),
    ("Dead Joint", dict(fault_type="dead", joint_id=0)),
    ("Noisy Joint", dict(fault_type="noisy", joint_id=0)),
    ("Stuck Joint", dict(fault_type="stuck", joint_id=0)),
    ("FL Leg Failure", dict(fault_type="dead", leg_joints=[0,1,2])),
]

for name, kwargs in tests:

    print("=" * 60)
    print(name)

    env.set_fault(**kwargs)

    obs, info = env.reset()

    obs, reward, terminated, truncated, info = env.step(action)

    print("Reward :", reward)
    print("Done   :", terminated)
