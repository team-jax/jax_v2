"""Servo calibration for the control page: the zeros in use, the ones in preset.json, and what may be sent. No ROS.

"This pose is 0" (zeros_here): every servo with power gets the angle it stands at as its zero. web_node saves that, gives
the device nodes the new zeros (set_preset with every servo of the node) and sends joint 0, the same servo angle: nothing
moves.
"""
from jax_common import preset
from jax_common.joints import with_zero

FINGER_IDS, SERVO_IDS = range(0, 6), range(6, 10)
# joint range the grasp chain commands (simulation, 164 cells x 7 yaws, 2026-11-29): a zero that leaves less makes the
# device node refuse a command in the middle of a grasp in some cells
POLICY_NEEDS = {0: (0.0, 30.0), 1: (0.0, 30.0), 2: (-30.0, 0.0), 3: (0.0, 2.9), 4: (0.0, 2.9), 5: (0.0, 60.0),
                6: (-172.2, 0.0), 7: (-55.4, 69.0), 8: (-68.6, 57.4), 9: (-8.6, 55.5)}


class ServoCal:
    def __init__(self, table, path):
        self.table, self.path = table, path
        self.error = ""
        self.saved = {}
        self.zeros = {}
        self.reload()

    def joint(self, i):
        return with_zero(self.table.by_motor("servo", i), self.zeros[i])

    def reload(self):
        """Back to the file (what /init uses). A bad file is reported and the table's zeros shown."""
        try:
            self.saved, self.error = preset.load(self.path, self.table), ""
        except ValueError as e:
            self.saved, self.error = preset.load("", self.table), str(e)
        self.zeros = dict(self.saved)

    def zeros_here(self, joint_deg):
        """({id: zero}, "") that make the pose now (joint -> deg as sent) the 0 pose, or (None, why). No servo moves:
        the zero becomes the servo angle it stands at."""
        out = dict(self.zeros)
        for i in self.zeros:
            j = self.joint(i)
            if j.joint in joint_deg:
                try:
                    out[i] = with_zero(j, round(j.zero_deg + j.sign * joint_deg[j.joint], 1)).zero_deg
                except ValueError as e:
                    return None, str(e)
        return out, ""

    def save(self, zeros):
        if not self.path:
            return False, "no preset file: set JAX_PRESET (docker/compose.yaml and scripts/web.sh do)"
        try:
            preset.save(self.path, zeros, self.table)
        except (OSError, ValueError) as e:
            return False, f"preset not saved: {e}"
        self.zeros, self.saved, self.error = dict(zeros), dict(zeros), ""
        return True, f"saved {self.path}"

    def snapshot(self):
        rows = []
        for i in sorted(self.zeros):
            j = self.joint(i)
            need = POLICY_NEEDS.get(i)
            warn = (f"정책이 쓰는 {need[0]:g}…{need[1]:g}° 중 {j.limit_deg[0]:g}…{j.limit_deg[1]:g}° 만 됨: 일부 칸에서 잡기가 멈춤"
                    if need and (j.limit_deg[0] > need[0] + 1e-9 or j.limit_deg[1] < need[1] - 1e-9) else "")
            rows.append({"id": i, "name": j.name, "joint": j.joint, "zero": self.zeros[i], "saved": self.saved[i],
                         "lo": j.limit_deg[0], "hi": j.limit_deg[1], "warn": warn})
        return {"rows": rows, "file": self.path, "error": self.error}
