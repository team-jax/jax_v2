import os

import pytest

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
DEPLOY = os.path.join(REPO, "models", "deploy")
URDF = os.path.join(REPO, "models", "robot_v3", "urdf", "JAXV3_Assembly.urdf")


@pytest.fixture(scope="session")
def tables():
    from jax_policy.tables import Tables
    return Tables.load(DEPLOY)

EX = os.path.join(DEPLOY, "handover_state_25550_example.json")
# README 5.4 "사전 파지, 깊게 + 굴림 (기준 큐브)" (arm bundle) + open hand (thumb first joint -30)
PREGRASP_00_ARM_DEG = (-16.80, 0.0, 1.53, 58.45, -5.35, 39.48, 3.68, -170.1)
OPEN_HAND_DEG = (0.0, 0.0, -30.0, 0.0, 0.0, 0.0)


def q14_from_bundles(arm_deg, finger_deg):
    """Arm bundle (ARM_IDS) + finger bundle (FINGER_IDS), deg -> (14,) Isaac order, rad."""
    import numpy as np
    from jax_policy.constants import ARM_IDS, FINGER_IDS
    q = np.zeros(14)
    q[list(ARM_IDS)] = np.radians(arm_deg)
    q[list(FINGER_IDS)] = np.radians(finger_deg)
    return q


def pregrasp_00_q14():
    return q14_from_bundles(PREGRASP_00_ARM_DEG, OPEN_HAND_DEG)


def quat_angle_deg(a, b):
    import numpy as np
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = abs(float(np.dot(a / np.linalg.norm(a), b / np.linalg.norm(b))))
    return float(np.degrees(2 * np.arccos(min(d, 1.0))))


def rot_angle_deg(Ra, Rb):
    import numpy as np
    c = (np.trace(Ra.T @ Rb) - 1) / 2
    return float(np.degrees(np.arccos(min(max(c, -1.0), 1.0))))
