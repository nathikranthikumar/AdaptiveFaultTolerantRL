import mujoco
import mujoco.viewer
from pathlib import Path

MODEL_PATH = (
    Path(__file__).resolve().parents[1]
    / "assets"
    / "robots"
    / "mujoco_menagerie"
    / "boston_dynamics_spot"
    / "scene.xml"
)

print(f"Loading model: {MODEL_PATH}")

model = mujoco.MjModel.from_xml_path(str(MODEL_PATH))
data = mujoco.MjData(model)

print(f"Model loaded successfully!")
print(f"Number of joints: {model.njnt}")
print(f"Number of actuators: {model.nu}")

with mujoco.viewer.launch_passive(model, data) as viewer:
    while viewer.is_running():
        mujoco.mj_step(model, data)
        viewer.sync()
