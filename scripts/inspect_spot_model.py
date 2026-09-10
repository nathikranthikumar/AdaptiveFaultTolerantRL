import mujoco

from robots.spot_robot import SpotRobot


robot = SpotRobot()

model = robot.model
data = robot.data

print("=" * 70)
print("MUJOCO SPOT MODEL DIAGNOSTIC")
print("=" * 70)

print(f"Model name       : {model.names.decode() if isinstance(model.names, bytes) else model.names}")
print(f"nq               : {model.nq}")
print(f"nv               : {model.nv}")
print(f"nu               : {model.nu}")
print(f"nbody            : {model.nbody}")
print(f"njnt             : {model.njnt}")
print(f"ngeom            : {model.ngeom}")
print(f"timestep         : {model.opt.timestep}")
print(f"control steps    : 10")

control_dt = model.opt.timestep * 10
control_hz = 1.0 / control_dt

print(f"control dt       : {control_dt}")
print(f"control frequency: {control_hz} Hz")

print()
print("=" * 70)
print("JOINTS")
print("=" * 70)

for i in range(model.njnt):
    name = mujoco.mj_id2name(
        model,
        mujoco.mjtObj.mjOBJ_JOINT,
        i,
    )

    print(
        f"joint {i:2d}: "
        f"{name:30s} "
        f"type={model.jnt_type[i]} "
        f"qposadr={model.jnt_qposadr[i]} "
        f"dofadr={model.jnt_dofadr[i]}"
    )

print()
print("=" * 70)
print("ACTUATORS")
print("=" * 70)

for i in range(model.nu):

    name = mujoco.mj_id2name(
        model,
        mujoco.mjtObj.mjOBJ_ACTUATOR,
        i,
    )

    joint_id = model.actuator_trnid[i, 0]

    joint_name = mujoco.mj_id2name(
        model,
        mujoco.mjtObj.mjOBJ_JOINT,
        joint_id,
    )

    print(
        f"actuator {i:2d}: "
        f"{name:30s} "
        f"joint={joint_name}"
    )

    print(
        f"    ctrlrange = {model.actuator_ctrlrange[i]}"
    )

    print(
        f"    gear      = {model.actuator_gear[i]}"
    )

print()
print("=" * 70)
print("INITIAL STATE")
print("=" * 70)

print("qpos shape:", data.qpos.shape)
print("qvel shape:", data.qvel.shape)
print("ctrl shape:", data.ctrl.shape)

print("qpos:")
print(data.qpos)

print()
print("qvel:")
print(data.qvel)

print()
print("ctrl:")
print(data.ctrl)

print("=" * 70)
