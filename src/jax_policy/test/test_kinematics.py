"""Plan 4 Task 2: forward kinematics and hand Jacobian against the handover records (README 7.8)."""
import json

import numpy as np
from conftest import EX, URDF, pregrasp_00_q14, q14_from_bundles, quat_angle_deg

from jax_policy.constants import IK_JOINTS
from jax_policy.kinematics import Kinematics


def test_handover_examples():                     # 4 envs, sim frame (base_link at robot_base_pos_m)
    for e in json.load(open(EX))["envs"]:
        k = Kinematics(URDF, base_pos=e["robot_base_pos_m"])
        f = k.fk(q14_from_bundles(e["arm_q_deg"], e["finger_q_deg"]))
        assert np.linalg.norm(f.hand_pos - e["hand_pos_m"]) < 0.002, (f.hand_pos, e["hand_pos_m"])
        assert np.linalg.norm(f.tip_mid - e["fingertip_mid_pos_m"]) < 0.002, (f.tip_mid, e["fingertip_mid_pos_m"])
        assert quat_angle_deg(f.hand_quat_wxyz, e["hand_quat_wxyz"]) < 1.0


def test_doc_frame_hand_at_L():                   # ARCHITECTURE §5.5: README 7.8 pose -> hand (-0.2636, 0.2956, 0.9448)
    e = json.load(open(EX))["envs"][0]
    f = Kinematics(URDF).fk(q14_from_bundles(e["arm_q_deg"], e["finger_q_deg"]))
    assert np.linalg.norm(f.hand_pos - [-0.2636, 0.2956, 0.9448]) < 0.002, f.hand_pos


def test_jacobian_matches_finite_difference():
    k, q = Kinematics(URDF), pregrasp_00_q14()
    J, h = k.hand_jacobian(q), 1e-6
    R0 = k.fk(q).hand_R
    for c, j in enumerate(IK_JOINTS):
        dq = np.zeros(14)
        dq[j] = h
        fp, fm = k.fk(q + dq), k.fk(q - dq)
        assert np.allclose((fp.hand_pos - fm.hand_pos) / (2 * h), J[:3, c], atol=1e-5), j
        W = (fp.hand_R - fm.hand_R) / (2 * h) @ R0.T              # d R / dq R^T = [w]x
        w = np.array([W[2, 1], W[0, 2], W[1, 0]])
        assert np.allclose(w, J[3:, c], atol=1e-5), (j, w, J[3:, c])
