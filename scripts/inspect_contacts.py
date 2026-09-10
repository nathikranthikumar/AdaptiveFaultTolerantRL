from robots.spot_robot import SpotRobot


robot = SpotRobot()

print("=" * 70)
print("MUJOCO GEOMETRY INSPECTION")
print("=" * 70)

print("\nTotal geoms:", robot.model.ngeom)

print("\nGeometry names:")

for geom_id in range(robot.model.ngeom):

    name = robot.model.geom(geom_id).name

    print(
        f"Geom {geom_id:3d} : {name}"
    )

print("\n" + "=" * 70)
print("GROUND / FOOT CANDIDATES")
print("=" * 70)

for geom_id in range(robot.model.ngeom):

    name = robot.model.geom(geom_id).name

    if name is None:
        continue

    name_lower = name.lower()

    if any(
        key in name_lower
        for key in (
            "foot",
            "toe",
            "paw",
            "ground",
            "floor",
            "plane",
        )
    ):

        print(
            f"Geom {geom_id:3d} : {name}"
        )
        
def inspect_runtime_contacts(robot):
    robot.data.ncon
    contact = robot.data.contact[i]

    geom1 = contact.geom1
    geom2 = contact.geom2
    
    name1 = robot.model.geom(geom1).name
    name2 = robot.model.geom(geom2).name

    print(
        f"Contact {i}: "
        f"{geom1} ({name1}) <-> "
        f"{geom2} ({name2})"
    )
    
        
