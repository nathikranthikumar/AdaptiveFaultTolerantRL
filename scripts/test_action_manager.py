import numpy as np

from actions.action_manager import ActionManager

manager = ActionManager()

action = np.array(
    [-2.0, -1.0, -0.5, 0.0, 0.5, 1.0,
      2.0,  1.5, -3.0, 0.25, -0.25, 0.75],
    dtype=np.float32
)

processed = manager.process_action(action)

print("=" * 60)
print("Original Action")
print(action)

print("\nProcessed Action")
print(processed)
