"""
MuJoCo visualization and video recording for
fault-tolerant quadruped locomotion.

Policies:
    1. Healthy PPO
    2. Fault-Tolerant PPO

Conditions:
    healthy
    FL dead
    FR dead
    HL dead
    HR dead

Outputs:
    MP4 videos
    PNG screenshots
"""

import os
import time
import numpy as np
import imageio

import mujoco
import mujoco.viewer

from stable_baselines3 import PPO

from environments.quadruped_env import QuadrupedEnv


# ============================================================
# CONFIGURATION
# ============================================================

HEALTHY_MODEL = (
    "results/healthy/seed_0/models/"
    "healthy_seed_0.zip"
)

FAULT_TOLERANT_MODEL = (
    "results/fault_tolerant/seed_0/models/"
    "fault_tolerant_seed_0.zip"
)

VIDEO_DIR = "results/visualization/videos"
IMAGE_DIR = "results/visualization/images"

os.makedirs(VIDEO_DIR, exist_ok=True)
os.makedirs(IMAGE_DIR, exist_ok=True)


NUM_STEPS = 1000

# Render approximately 30 FPS
VIDEO_FPS = 30

# Capture one screenshot every N simulation steps
SCREENSHOT_INTERVAL = 250


# ============================================================
# LEG / ACTUATOR MAPPING
# ============================================================

LEG_JOINTS = {

    "healthy": [],

    "FL": [0, 1, 2],

    "FR": [3, 4, 5],

    "HL": [6, 7, 8],

    "HR": [9, 10, 11],
}


# ============================================================
# POLICY LOADING
# ============================================================

print("=" * 80)
print("LOADING PPO POLICIES")
print("=" * 80)

print("\nLoading healthy policy:")
print(HEALTHY_MODEL)

healthy_model = PPO.load(
    HEALTHY_MODEL,
    device="cpu",
)

print("Healthy policy loaded.")


print("\nLoading fault-tolerant policy:")
print(FAULT_TOLERANT_MODEL)

fault_tolerant_model = PPO.load(
    FAULT_TOLERANT_MODEL,
    device="cpu",
)

print("Fault-tolerant policy loaded.")


# ============================================================
# VIDEO NAME
# ============================================================

def video_name(policy_name, condition):

    return os.path.join(
        VIDEO_DIR,
        f"{policy_name}_{condition}.mp4"
    )


# ============================================================
# IMAGE NAME
# ============================================================

def image_name(policy_name, condition, step):

    return os.path.join(
        IMAGE_DIR,
        f"{policy_name}_{condition}_step_{step:04d}.png"
    )


# ============================================================
# CAMERA
# ============================================================

def configure_camera(viewer, env):

    """
    Configure a useful camera for quadruped locomotion.
    """

    viewer.cam.azimuth = 90
    viewer.cam.elevation = -20
    viewer.cam.distance = 2.8

    # Follow robot body if possible
    viewer.cam.lookat[:] = np.array(
        [0.0, 0.0, 0.30]
    )


# ============================================================
# RENDER ONE EXPERIMENT
# ============================================================

def render_experiment(
    model,
    policy_name,
    condition,
):

    print("\n" + "=" * 80)
    print("VISUALIZATION")
    print(f"Policy    : {policy_name}")
    print(f"Condition : {condition}")
    print("=" * 80)

    # --------------------------------------------------------
    # Environment
    # --------------------------------------------------------

    env = QuadrupedEnv(
        randomize_faults=False
    )

    # --------------------------------------------------------
    # Reset
    # --------------------------------------------------------

    obs, info = env.reset()

    # --------------------------------------------------------
    # Fixed forward command
    # --------------------------------------------------------

    env.command_manager.set_fixed_command(0.5)

    # --------------------------------------------------------
    # IMPORTANT:
    # Fault is injected AFTER reset
    # --------------------------------------------------------

    if condition != "healthy":

        env.fault_injector.set_leg_fault(
            fault_type="leg_dead",
            leg_joints=LEG_JOINTS[condition],
            severity=1.0,
        )

    # --------------------------------------------------------
    # MuJoCo model/data
    # --------------------------------------------------------

    robot = env.unwrapped.robot

    model_mj = robot.model
    data_mj = robot.data

    print("\nMuJoCo model:")
    print("Joints    :", model_mj.njnt)
    print("Actuators :", model_mj.nu)

    # --------------------------------------------------------
    # Video writer
    # --------------------------------------------------------

    output_video = video_name(
        policy_name,
        condition
    )

    print("\nVideo:")
    print(output_video)

    writer = imageio.get_writer(
        output_video,
        fps=VIDEO_FPS,
        codec="libx264",
        quality=8,
    )

    # --------------------------------------------------------
    # Launch MuJoCo viewer
    # --------------------------------------------------------
    renderer = mujoco.Renderer(
        model_mj,
        height=480,
        width=640,
    )
    with mujoco.viewer.launch_passive(
        model_mj,
        data_mj,
        show_left_ui=False,
        show_right_ui=False,
    ) as viewer:

        configure_camera(
            viewer,
            env
        )

        # ----------------------------------------------------
        # Simulation
        # ----------------------------------------------------

        for step in range(NUM_STEPS):

            # -----------------------------------------------
            # PPO action
            # -----------------------------------------------

            action, _ = model.predict(
                obs,
                deterministic=True,
            )

            # -----------------------------------------------
            # Environment step
            # -----------------------------------------------

            obs, reward, terminated, truncated, info = (
                env.step(action)
            )

            # -----------------------------------------------
            # Update viewer
            # -----------------------------------------------

            viewer.sync()

            # -----------------------------------------------
            # Capture rendered frame
            # -----------------------------------------------

            renderer = mujoco.Renderer(
                model_mj,
                height=480,
                width=640,
            )

            renderer.update_scene(
                data_mj,
                camera=viewer.cam,
            )

            frame = renderer.render()

            writer.append_data(frame)

            # -----------------------------------------------
            # Save representative screenshots
            # -----------------------------------------------

            if (
                step == 0
                or
                step % SCREENSHOT_INTERVAL == 0
            ):

                filename = image_name(
                    policy_name,
                    condition,
                    step
                )

                imageio.imwrite(
                    filename,
                    frame
                )

                print(
                    f"Captured frame: step {step}"
                )

            # -----------------------------------------------
            # Stop if environment terminates
            # -----------------------------------------------

            if terminated or truncated:

                print(
                    "Episode terminated at step:",
                    step
                )

                break

            # -----------------------------------------------
            # Small delay for interactive visualization
            # -----------------------------------------------

            time.sleep(
                1.0 / VIDEO_FPS
            )

    writer.close()

    env.close()

    print("\nVideo completed:")
    print(output_video)


# ============================================================
# EXPERIMENT LIST
# ============================================================

experiments = [

    (
        healthy_model,
        "healthy_policy",
        "healthy",
    ),

    (
        healthy_model,
        "healthy_policy",
        "FL",
    ),

    (
        healthy_model,
        "healthy_policy",
        "FR",
    ),

    (
        healthy_model,
        "healthy_policy",
        "HL",
    ),

    (
        healthy_model,
        "healthy_policy",
        "HR",
    ),

    (
        fault_tolerant_model,
        "fault_tolerant_policy",
        "healthy",
    ),

    (
        fault_tolerant_model,
        "fault_tolerant_policy",
        "FL",
    ),

    (
        fault_tolerant_model,
        "fault_tolerant_policy",
        "FR",
    ),

    (
        fault_tolerant_model,
        "fault_tolerant_policy",
        "HL",
    ),

    (
        fault_tolerant_model,
        "fault_tolerant_policy",
        "HR",
    ),

]


# ============================================================
# RUN
# ============================================================

for model, policy_name, condition in experiments:

    render_experiment(
        model,
        policy_name,
        condition,
    )


print("\n" + "=" * 80)
print("ALL VISUALIZATION EXPERIMENTS COMPLETED")
print("=" * 80)

print("\nVideos:")
print(VIDEO_DIR)

print("\nImages:")
print(IMAGE_DIR)
