from robots.spot_robot import SpotRobot

robot = SpotRobot()

model = robot.model

print("=" * 60)
print("SPOT ROBOT DIAGNOSTICS")
print("=" * 60)

print("\nModel Information")
print("-----------------")
print(f"Number of bodies      : {model.nbody}")
print(f"Number of joints      : {model.njnt}")
print(f"Number of actuators   : {model.nu}")
print(f"Number of geoms       : {model.ngeom}")
print(f"Number of sensors     : {model.nsensor}")

print("\nJoint Names")
print("-----------------")
for i in range(model.njnt):
    print(f"{i:2d}: {robot.model.joint(i).name}")

print("\nActuator Names")
print("-----------------")
for i in range(model.nu):
    print(f"{i:2d}: {robot.model.actuator(i).name}")

print("\nBody Names")
print("-----------------")
for i in range(model.nbody):
    print(f"{i:2d}: {robot.model.body(i).name}")

print("\nGeometry Names")
print("-----------------")
for i in range(model.ngeom):
    print(f"{i:2d}: {robot.model.geom(i).name}")
