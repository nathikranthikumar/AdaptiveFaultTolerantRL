from robots.spot_robot import SpotRobot
from evaluation.paper_metrics import PaperMetrics


robot = SpotRobot()
metrics = PaperMetrics()

robot.reset()

print("=" * 70)
print("PAPER CONTACT METRIC TEST")
print("=" * 70)

for step in range(1000):

    robot.apply_action([0.0] * 12)
    robot.step()

    if step % 100 == 0:

        count = metrics.get_contact_count(robot)

        print(
            f"Step {step:4d} | "
            f"MuJoCo contacts = {robot.data.ncon} | "
            f"Foot contacts = {count}"
        )

print("=" * 70)
print("CONTACT METRIC TEST COMPLETED")
print("=" * 70)
