"""Fixed values of the model README (JaxIsaacLab artifacts/deploy_2026-11-05, commit f0a0e7e).

Joint order is Isaac order (README 5.1), angles in the document sign convention (= robot_v3 URDF).
Positions are in the document world frame (README 4): z up, floor z = 0, shoulder pitch axis (0, 0.16, 1.2075).
"""
import math

import numpy as np

DT = 1.0 / 60.0

JOINTS = (
    "shoulder_pitch_to_shoulder_roll",   # 0 shoulder pitch (AK45 1)
    "shoulder_roll_to_shoulder_yaw",     # 1 shoulder roll  (AK45 2)
    "shoulder_yaw_to_upper_arm",         # 2 shoulder yaw   (AK45 3)
    "upper_arm_to_under_arm",            # 3 elbow          (AK45 4)
    "under_arm_to_wrist_pitch",          # 4 forearm roll
    "wrist_pitch_to_wrist_yaw",          # 5 wrist pitch
    "wrist_yaw_to_hand_base",            # 6 wrist yaw (hand twist)
    "hand_base_to_finger_1_1",           # 7
    "hand_base_to_finger_2_1",           # 8
    "hand_base_to_rotation_base",        # 9 RotationBody
    "finger_1_1_to_finger_1_2",          # 10
    "finger_1_2_to_finger_2_2",          # 11
    "rotation_base_to_finger_3_1",       # 12 thumb first joint
    "finger_3_1_to_finger_3_2",          # 13 thumb second joint
)
ARM_IDS = (0, 1, 2, 3, 4, 5, 6, 9)       # README 5.2 arm bundle: arm 7 + RotationBody last
FINGER_IDS = (7, 8, 12, 10, 11, 13)      # README 5.2 finger bundle: first joints 1, 2, thumb; then second joints
IK_JOINTS = (0, 2, 3, 4, 5, 6)           # README 7.6: lift IK joints (no shoulder roll)

# README 5.1, V3 URDF limits (targets are clipped to these)
LIMITS_V3_DEG = np.array([[-45, 45], [0, 50], [-90, 240], [-100, 100], [-90, 90], [-90, 90], [-120, 120],
                          [-90, 90], [-90, 90], [-180, 0], [0, 120], [0, 120], [-90, 90], [0, 120]], float)
# README 8.1: observation normalization uses the V2 limits (shoulder roll 0-45, elbow +-105)
LIMITS_V2_DEG = LIMITS_V3_DEG.copy()
LIMITS_V2_DEG[1] = [0, 45]
LIMITS_V2_DEG[3] = [-105, 105]
LIMITS_V3_RAD = np.radians(LIMITS_V3_DEG)

CUBE_REF_XY = (-0.285, 0.26)             # README 7.1 / 10
OBS_REF = (0.0, 0.0, 0.3575)             # README 4 observation reference point
D_SPEC = 0.4725                          # shoulder axis -> table top (m), ARCHITECTURE §5.3
BASE_POS = (0.0, 0.01, -0.005)           # base_link in the document frame (README 4)
BASE_YAW = -math.pi / 2                  # base x = world -y, base y = world x

# README 7.1 P_geo knots: (t s, arm bundle deg); the t = 0 knot is the hanging pose
P_GEO_KNOTS = (
    (0.0, (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)),
    (5.0, (-28.8, 0.0, 2.5, 89.1, -5.6, 20.8, -6.6, -170.1)),
    (5.6, (-24.6, 0.0, 2.5, 87.0, -5.6, 18.7, -6.6, -170.1)),
    (6.2, (-20.4, 0.0, 2.5, 84.4, -5.6, 17.0, -6.6, -170.1)),
    (6.8, (-16.1, 0.0, 2.5, 81.4, -5.6, 15.8, -6.6, -170.1)),
    (7.4, (-11.7, 0.0, 2.5, 77.8, -5.6, 15.0, -6.6, -170.1)),
    (8.0, (-7.3, 0.0, 2.5, 73.7, -5.6, 14.7, -6.6, -170.1)),
)
S_EARLY_S = 2.0                          # README 7.1: S knot (2.0 s: S_0) puts the shift in early
Q_L_DEG = (0.0, 0.0, 7.2, 90.0, 0.0, -2.6, 0.0)   # README 7.7 L pose (servo mode), arm 7
ROTATION_BODY_GRASP_DEG = -170.0         # README 7.4
PUSH_ROLL_DEG = 12.0                     # README 7.3: wrist yaw added to the push delta
TABLE_BLEND_M = 0.03                     # README 7.1: m3c / p3c tables are -3 / +3 cm
