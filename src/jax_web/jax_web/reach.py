"""Manual grasp offsets the model accepts (reach_mask_v65, README 10), for the page (2026-11-29). No ROS.

robot_service refuses a manual cube outside the mask ("manual cube out of reach", jax_robot.grasp_logic.ManualCube)
only after 잡기 is pressed; the page asks first. check() is the same function robot_service uses
(jax_policy Tables.reachable), so the page and the robot cannot disagree. grid() is for drawing the map.
"""
from jax_policy.paths import default_deploy_dir
from jax_policy.tables import Tables


class Reach:
    def __init__(self, tables):
        self.tables = tables

    @staticmethod
    def load(deploy_dir=None):
        return Reach(Tables.load(deploy_dir or default_deploy_dir()))

    def check(self, dx: float, dy: float) -> bool:
        return bool(self.tables.reachable(float(dx), float(dy)))

    def grid(self) -> dict:
        m = self.tables.mask
        return {"gx": [float(v) for v in m["gx"]], "gy": [float(v) for v in m["gy"]],
                "valid": [[bool(b) for b in row] for row in m["valid"]]}
