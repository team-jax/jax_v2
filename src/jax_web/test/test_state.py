"""StateModel: the snapshot web_node pushes to the browser (plan 8 Task 1). No ROS."""
import json

import pytest

from jax_web.state import StateModel

AK = ["shoulder_pitch_to_shoulder_roll", "shoulder_roll_to_shoulder_yaw", "shoulder_yaw_to_upper_arm",
      "upper_arm_to_under_arm"]
T0 = 100.0


@pytest.fixture
def m():
    return StateModel(ak45_joints=AK)


def test_mode_sim_only_while_sim_status_fresh(m):
    assert m.snapshot(T0)["mode"] == "REAL"
    m.on_sim_status(T0)
    assert m.snapshot(T0 + 1.9)["mode"] == "SIM"
    assert m.snapshot(T0 + 2.1)["mode"] == "REAL"


def test_can_motors_and_flags(m):
    assert m.snapshot(T0)["can"]["level"] == "none"
    m.on_can_status(1, {"armed": "true", "estop": "false", "ak45_1": "None", "ak45_2": "NeedsRearm"}, T0)
    can = m.snapshot(T0)["can"]
    assert can["level"] == "warn"
    assert can["armed"] is True and can["estop"] is False
    assert can["motors"]["1"] == "None" and can["motors"]["2"] == "NeedsRearm"
    m.on_can_status(2, {"armed": "false", "estop": "true"}, T0)
    can = m.snapshot(T0)["can"]
    assert can["level"] == "error" and can["armed"] is False and can["estop"] is True


def test_grip_rule(m):
    # README 6.1 order: first links f1, f2, thumb; then distal f1, f2, thumb -> f1 = 0.4, thumb = 0.3
    m.on_pressure([0.2, 0.0, 0.0, 0.2, 0.0, 0.3], T0)
    s = m.snapshot(T0)
    assert s["grip"] is True
    assert s["pressure_n"] == pytest.approx([0.2, 0.0, 0.0, 0.2, 0.0, 0.3])
    m.on_pressure([0.1] * 6, T0)
    assert m.snapshot(T0)["grip"] is False


def test_stale_flags(m):
    assert m.snapshot(T0)["stale"] == {"can": True, "ak45": True, "pressure": True}
    m.on_pressure([0.0] * 6, T0)
    m.on_can_status(0, {}, T0)
    m.on_ak45(AK, [0.0] * 4, T0)
    assert m.snapshot(T0 + 0.9)["stale"] == {"can": False, "ak45": False, "pressure": False}
    assert m.snapshot(T0 + 1.1)["stale"]["pressure"] is True


def test_ak45_degrees_by_joint_name(m):
    assert m.snapshot(T0)["ak45_deg"] == [None] * 4
    m.on_ak45([AK[3], AK[0]], [0.5, -0.25], T0)
    deg = m.snapshot(T0)["ak45_deg"]
    assert deg[0] == pytest.approx(-14.3239, abs=1e-3) and deg[3] == pytest.approx(28.6479, abs=1e-3)
    assert deg[1] is None and deg[2] is None


def test_vision_cube_and_camera(m):
    assert m.snapshot(T0)["cube"]["valid"] is False and m.snapshot(T0)["camera"] is False
    m.on_vision(True, (-0.295, 0.27), 12.0, T0)
    m.on_camera(T0)
    s = m.snapshot(T0)
    assert s["cube"] == {"valid": True, "x": pytest.approx(-0.295), "y": pytest.approx(0.27),
                         "yaw": pytest.approx(12.0), "base": None}
    assert s["camera"] is True
    m.on_vision(False, None, 0.0, T0 + 0.1)
    assert m.snapshot(T0 + 0.1)["cube"]["valid"] is False
    m.on_vision(True, (-0.295, 0.27), 12.0, T0 + 0.2)
    assert m.snapshot(T0 + 1.3)["cube"]["valid"] is False          # no frame for 1.1 s
    assert m.snapshot(T0 + 1.3)["camera"] is False


def test_joint_states(m):
    m.on_joint_states(["a", "b"], [0.1, 0.2])
    m.on_joint_states(["b"], [0.3])
    assert m.snapshot(T0)["joints"] == {"a": pytest.approx(0.1), "b": pytest.approx(0.3)}


def test_grasp_running_until_result(m):
    g = m.snapshot(T0)["grasp"]
    assert g == {"running": False, "stage": "", "t": 0.0, "last": None}
    m.on_grasp_feedback("raise", 0.5)
    m.on_grasp_feedback("push", 4.25)
    g = m.snapshot(T0)["grasp"]
    assert g["running"] is True and g["stage"] == "push" and g["t"] == pytest.approx(4.25)
    m.on_grasp_result(True, "done", "done: cube held up")
    g = m.snapshot(T0)["grasp"]
    assert g["running"] is False and g["stage"] == "done"
    assert g["last"] == {"success": True, "stage": "done", "message": "done: cube held up"}


def test_snapshot_is_json_serialisable(m):
    m.on_can_status(0, {"armed": "true", "estop": "false", "ak45_1": "None"}, T0)
    m.on_sim_status(T0)
    m.on_ak45(AK, [0.1, 0.2, 0.3, 0.4], T0)
    m.on_pressure([0.1] * 6, T0)
    m.on_vision(True, (-0.3, 0.2), 5.0, T0)
    m.on_joint_states(AK, [0.1, 0.2, 0.3, 0.4])
    m.on_grasp_feedback("grasp", 8.0)
    m.on_grasp_result(False, "aborted", "x")
    m.on_camera(T0)
    s = m.snapshot(T0)
    back = json.loads(json.dumps(s))
    assert set(back) >= {"mode", "can", "ak45_deg", "pressure_n", "grip", "cube", "joints", "grasp", "camera",
                         "stale"}


# ------------------------------------------------------------------ plan 8 Task 5: 3D view and overlay inputs
def test_camera_pose_and_intrinsics(m):
    assert m.snapshot(T0)["camera_pose"] is None
    m.on_camera_pose([0.005, -0.106, 1.344], [0.1, 0.2, 0.3, 0.9])
    cp = m.snapshot(T0)["camera_pose"]
    assert cp["p"] == pytest.approx([0.005, -0.106, 1.344]) and cp["q"] == pytest.approx([0.1, 0.2, 0.3, 0.9])
    assert cp["K"] is None                                         # no camera_info yet
    m.on_camera_info(848, 480, 600.0, 601.0, 424.5, 240.5)
    cp = m.snapshot(T0)["camera_pose"]
    assert cp["K"] == {"w": 848, "h": 480, "fx": 600.0, "fy": 601.0, "cx": 424.5, "cy": 240.5}
    json.dumps(m.snapshot(T0))


def test_cube_used_from_marker_until_stale(m):
    assert m.snapshot(T0)["cube_used"] is None
    m.on_cube_used([0.25, -0.3, 0.765], [0.0, 0.0, 0.1, 0.995], T0)
    cu = m.snapshot(T0 + 0.9)["cube_used"]
    assert cu["p"] == pytest.approx([0.25, -0.3, 0.765]) and cu["q"] == pytest.approx([0.0, 0.0, 0.1, 0.995])
    assert m.snapshot(T0 + 1.1)["cube_used"] is None
    json.dumps(m.snapshot(T0))


def test_vision_cube_carries_base_position(m):
    m.on_vision(True, (-0.295, 0.27), 12.0, T0, base_xyz=(0.26, -0.295, 0.765))
    assert m.snapshot(T0)["cube"]["base"] == pytest.approx([0.26, -0.295, 0.765])
    m.on_vision(False, None, 0.0, T0)
    assert m.snapshot(T0)["cube"]["valid"] is False
