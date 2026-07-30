from robots.spot_robot import SpotRobot


robot = SpotRobot()

print("=" * 60)
print("VELOCITY FRAME TEST")
print("=" * 60)

print("World-frame velocity:")
print(robot.get_base_linear_velocity())

print()

print("Body-frame velocity:")
print(robot.get_base_body_velocity())

print()

print("Forward body velocity:")
print(robot.get_base_body_velocity()[0])
