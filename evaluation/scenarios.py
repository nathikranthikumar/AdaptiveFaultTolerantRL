from dataclasses import dataclass
from typing import Optional, List

# ============================================================
# Fault Scenario
# ============================================================

@dataclass
class FaultScenario:

    name: str

    fault_type: str

    severity: float = 0.0

    joint: Optional[int] = 0

    leg_joints: Optional[List[int]] = None


# ============================================================
# Healthy
# ============================================================

HEALTHY = FaultScenario(
    name="Healthy",
    fault_type="healthy",
)


# ============================================================
# Severity Evaluation
# ============================================================

WEAK_25 = FaultScenario(
    "25% Torque loss",
    "weak",
    0.25,
)

WEAK_50 = FaultScenario(
    "50% Torque loss",
    "weak",
    0.50,
)

WEAK_75 = FaultScenario(
    "75% Torque loss",
    "weak",
    0.75,
)

DEAD = FaultScenario(
    "Dead Joint",
    "dead",
    1.0,
)


# ============================================================
# Fault Types
# ============================================================

NOISY = FaultScenario(
    "Noisy Joint",
    "noisy",
    1.0,
)

STUCK = FaultScenario(
    "Stuck Joint",
    "stuck",
    1.0,
)


# ============================================================
# Complete Leg Failures
# ============================================================

FRONT_LEFT = FaultScenario(
    "Front Left",
    "leg_dead",
    1.0,
    leg_joints=[0,1,2],
)

FRONT_RIGHT = FaultScenario(
    "Front Right",
    "leg_dead",
    1.0,
    leg_joints=[3,4,5],
)

REAR_LEFT = FaultScenario(
    "Rear Left",
    "leg_dead",
    1.0,
    leg_joints=[6,7,8],
)

REAR_RIGHT = FaultScenario(
    "Rear Right",
    "leg_dead",
    1.0,
    leg_joints=[9,10,11],
)

MULTI_FAULTS = [

    {
        "name": "Two Dead Joints",
        "fault_type": "dead",
        "severity": 1.0,
        "joint_ids": [0, 6],
    },

    {
        "name": "Diagonal Failure",
        "fault_type": "dead",
        "severity": 1.0,
        "joint_ids": [0, 9],
    },
]
# ============================================================
# Collections
# ============================================================

SEVERITY_SCENARIOS = [

    HEALTHY,

    WEAK_25,

    WEAK_50,

    WEAK_75,

    DEAD,

]

FAULT_TYPE_SCENARIOS = [

    HEALTHY,

    WEAK_50,

    DEAD,

    NOISY,

    STUCK,

]

LEG_FAILURE_SCENARIOS = [

    FRONT_LEFT,

    FRONT_RIGHT,

    REAR_LEFT,

    REAR_RIGHT,

]

