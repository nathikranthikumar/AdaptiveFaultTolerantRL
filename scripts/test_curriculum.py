from curriculum.curriculum_manager import CurriculumManager

manager = CurriculumManager()

print("=" * 60)
print("Curriculum Progress")
print("=" * 60)

for i in range(20):

    manager.update()

    print(
        f"Iteration {manager.iteration:4d} "
        f"Max Velocity = {manager.get_max_velocity():.3f}"
    )
