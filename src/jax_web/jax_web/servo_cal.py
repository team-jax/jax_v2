"""Servo calibration for the control page: the zeros in use, the ones in preset.json, and what may be sent. No ROS.

A zero changes through the device node (set_preset with every servo of that node, then joint 0): the servo goes to its
new zero and the node's limits follow. The page's zeros always go out as a whole vector, so page and node agree.
"""
from jax_common import preset
from jax_common.joints import with_zero

STEP_MAX_DEG = 5.0              # one click; a servo moves at full speed
FINGER_IDS, SERVO_IDS = range(0, 6), range(6, 10)
# joint range the grasp chain commands (simulation, 164 cells x 7 yaws, 2026-11-29): a zero that leaves less makes the
# device node refuse a command in the middle of a grasp in some cells
POLICY_NEEDS = {0: (0.0, 30.0), 1: (0.0, 30.0), 2: (-30.0, 0.0), 3: (0.0, 2.9), 4: (0.0, 2.9), 5: (0.0, 60.0),
                6: (-172.2, 0.0), 7: (-55.4, 69.0), 8: (-8.6, 55.5), 9: (-68.6, 57.4)}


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

    def problem(self, i, zero):
        """Why servo i may not get this zero now, or ""."""
        if abs(zero - self.zeros[i]) > STEP_MAX_DEG + 1e-9:
            return f"servo {i}: {zero:g} is more than {STEP_MAX_DEG:g} deg from the zero now ({self.zeros[i]:g})"
        try:
            with_zero(self.table.by_motor("servo", i), zero)
        except ValueError as e:
            return str(e)
        return ""

    def device(self, i, zero=None):
        """(device node, its whole zero vector) with servo i at `zero`."""
        dev, ids = ("finger", FINGER_IDS) if i in FINGER_IDS else ("servo", SERVO_IDS)
        return dev, [float(zero) if k == i and zero is not None else self.zeros[k] for k in ids]

    def set(self, i, zero):
        self.zeros[i] = float(zero)

    def save(self):
        if not self.path:
            return False, "no preset file: set JAX_PRESET (docker/compose.yaml and scripts/web.sh do)"
        try:
            preset.save(self.path, self.zeros, self.table)
        except (OSError, ValueError) as e:
            return False, f"preset not saved: {e}"
        self.saved, self.error = dict(self.zeros), ""
        return True, f"saved {self.path} (used from the next Init on)"

    def snapshot(self):
        rows = []
        for i in sorted(self.zeros):
            j = self.joint(i)
            need = POLICY_NEEDS.get(i)
            warn = (f"정책이 쓰는 {need[0]:g}…{need[1]:g}° 중 {j.limit_deg[0]:g}…{j.limit_deg[1]:g}° 만 됨: 일부 칸에서 잡기가 멈춤"
                    if need and (j.limit_deg[0] > need[0] + 1e-9 or j.limit_deg[1] < need[1] - 1e-9) else "")
            rows.append({"id": i, "name": j.name, "joint": j.joint, "zero": self.zeros[i], "saved": self.saved[i],
                         "lo": j.limit_deg[0], "hi": j.limit_deg[1], "warn": warn})
        return {"rows": rows, "unsaved": [i for i in sorted(self.zeros) if self.zeros[i] != self.saved[i]],
                "file": self.path, "error": self.error}
