"""Manual grasp offsets the model accepts, for the page (2026-11-29: "manual cube out of reach: offset (+0.100,
+0.100) m" was only seen after pressing 잡기). Same check as robot_service (jax_policy Tables.reachable)."""
import numpy as np
import pytest

from jax_web.reach import Reach


@pytest.fixture(scope="module")
def reach():
    return Reach.load()


def test_grid_for_the_map(reach):
    g = reach.grid()
    assert len(g["gx"]) == 13 and len(g["gy"]) == 31
    assert len(g["valid"]) == 13 and all(len(r) == 31 for r in g["valid"])
    assert g["gx"][0] == pytest.approx(-0.20) and g["gx"][-1] == pytest.approx(0.04)
    assert g["gy"][0] == pytest.approx(-0.30) and g["gy"][-1] == pytest.approx(0.30)


def test_the_refused_offset_and_some_good_ones(reach):
    assert reach.check(0.10, 0.10) is False                     # the one refused live
    assert reach.check(0.0, 0.10) is True and reach.check(-0.10, 0.10) is True and reach.check(0.0, 0.0) is True
    assert reach.check(0.05, 0.0) is False                       # dx beyond the trained +0.04


def test_same_answer_as_robot_service(reach):
    from jax_robot.grasp_logic import GraspError, ManualCube
    for dx in np.arange(-0.22, 0.07, 0.03):
        for dy in np.arange(-0.32, 0.33, 0.04):
            try:
                ManualCube(dx, dy, 0.0, tables=reach.tables).start(0.0)
                robot = True
            except GraspError:
                robot = False
            assert reach.check(dx, dy) is robot, (dx, dy)
