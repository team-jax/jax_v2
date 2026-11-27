"""Forward kinematics and the hand Jacobian of robot_v3 (URDF_1109 task URDF), document world frame.

pinocchio builds the model from the URDF (meshes not needed); base_link is fixed at base_pos with yaw
base_yaw (README 4). Inputs are 14 joint angles in Isaac order (rad); the chain computes them from the
SENT targets, not encoders (README 7.6).
"""
import math
from dataclasses import dataclass

import numpy as np
import pinocchio as pin

from jax_policy.constants import BASE_POS, BASE_YAW, IK_JOINTS, JOINTS

HAND = "MG996R"
TIPS = ("Finger_1_2", "Finger_2_2", "Finger_3_2")


@dataclass
class Fk:
    hand_pos: np.ndarray        # (3,) hand link (MG996R) origin
    hand_R: np.ndarray          # (3, 3) hand orientation
    hand_quat_wxyz: np.ndarray  # (4,)
    tip_mid: np.ndarray         # (3,) mean of the three distal finger link origins


def _rot_z(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


class Kinematics:
    def __init__(self, urdf_path: str, base_pos=BASE_POS, base_yaw: float = BASE_YAW):
        self.model = pin.buildModelFromUrdf(urdf_path)
        self.data = self.model.createData()
        self.base_p = np.asarray(base_pos, float)
        self.base_R = _rot_z(base_yaw)
        self.q_idx = []
        self.v_idx = []
        for n in JOINTS:
            jid = self.model.getJointId(n)
            if jid >= self.model.njoints:
                raise ValueError(f"joint {n} not in {urdf_path}")
            self.q_idx.append(self.model.joints[jid].idx_q)
            self.v_idx.append(self.model.joints[jid].idx_v)
        self.hand_id = self.model.getFrameId(HAND)
        self.tip_ids = [self.model.getFrameId(t) for t in TIPS]

    def _q(self, q14):
        q = pin.neutral(self.model)
        q[self.q_idx] = np.asarray(q14, float)
        return q

    def fk(self, q14) -> Fk:
        pin.framesForwardKinematics(self.model, self.data, self._q(q14))
        to_w = lambda p: self.base_R @ p + self.base_p
        hand = self.data.oMf[self.hand_id]
        R = self.base_R @ hand.rotation
        x, y, z, w = pin.Quaternion(R).coeffs()
        tips = np.mean([to_w(self.data.oMf[i].translation) for i in self.tip_ids], axis=0)
        return Fk(to_w(hand.translation), R, np.array([w, x, y, z]), tips)

    def hand_jacobian(self, q14) -> np.ndarray:
        """(6, 6): [linear; angular] velocity of the hand link origin, world axes, columns IK_JOINTS."""
        J = pin.computeFrameJacobian(self.model, self.data, self._q(q14), self.hand_id,
                                     pin.ReferenceFrame.LOCAL_WORLD_ALIGNED)
        cols = [self.v_idx[j] for j in IK_JOINTS]
        J = J[:, cols]
        return np.vstack((self.base_R @ J[:3], self.base_R @ J[3:]))
