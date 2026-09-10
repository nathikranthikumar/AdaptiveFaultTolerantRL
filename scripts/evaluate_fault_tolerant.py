import numpy as np
from stable_baselines3 import PPO

from environments.quadruped_env import QuadrupedEnv


MODEL_PATH = "results/fault_tolerant/fault_tolerant_final"

EPISODES = 10


tests = [
    ("Healthy", {}),

    ("Weak Joint",
     dict(fault_type="weak",
          joint_id=0,
          severity=0.2)),

    ("Dead Joint",
     dict(fault_type="dead",
          joint_id=0)),

    ("Noisy Joint",
     dict(fault_type="noisy",
          joint_id=0)),

    ("Stuck Joint",
     dict(fault_type="stuck",
          joint_id=0)),

    ("Front Left Leg",
     dict(fault_type="dead",
          leg_joints=[0,1,2])),

    ("Front Right Leg",
     dict(fault_type="dead",
          leg_joints=[3,4,5])),

    ("Rear Left Leg",
     dict(fault_type="dead",
          leg_joints=[6,7,8])),

    ("Rear Right Leg",
     dict(fault_type="dead",
          leg_joints=[9,10,11])),
]


env = QuadrupedEnv()

model = PPO.load(MODEL_PATH, env=env,
    device="cpu",)

print("="*70)
print("FAULT-TOLERANT POLICY EVALUATION")
print("="*70)

for name, kwargs in tests:

    print("\n" + "="*70)
    print(name)
    print("="*70)

    env.set_fault(**kwargs)

    rewards = []
    lengths = []

    for ep in range(EPISODES):

        obs, info = env.reset()

        done = False
        total_reward = 0
        steps = 0

        while not done:

            action, _ = model.predict(obs, deterministic=True)

            obs, reward, terminated, truncated, info = env.step(action)

            total_reward += reward
            steps += 1

            done = terminated or truncated

        rewards.append(total_reward)
        lengths.append(steps)

    print(f"Reward : {np.mean(rewards):.2f} ± {np.std(rewards):.2f}")
    print(f"Length : {np.mean(lengths):.1f}")
