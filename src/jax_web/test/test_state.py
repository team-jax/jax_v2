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


# ------------------------------------------------------------------ control page (2026-11-29)
def test_ak45_feedback_rows(m):
    s = m.snapshot(T0)
    assert s["ak45_fb"] == [] and s["ctl_stale"]["fb"] is True
    m.on_ak45_feedback([1, 2], [10.0, -5.5], [0.4, -0.1], [45, 61], [0, 3], [0.01, float("inf")], [True, False], T0)
    rows = m.snapshot(T0 + 0.5)["ak45_fb"]
    assert rows[0] == {"id": 1, "pos": 10.0, "cur": 0.4, "temp": 45, "err": 0, "age": 0.01, "cmd": True}
    assert rows[1]["age"] is None and rows[1]["err"] == 3 and rows[1]["cmd"] is False
    assert m.snapshot(T0 + 0.5)["ctl_stale"]["fb"] is False
    assert m.snapshot(T0 + 1.5)["ctl_stale"]["fb"] is True
    json.dumps(m.snapshot(T0))


def test_servo_state_degrees(m):
    m.on_servo_state(["hand_base_to_finger_1_1", "wrist_yaw_to_hand_base"], [0.5, -0.25], T0)
    sd = m.snapshot(T0)["servo_deg"]
    assert abs(sd["hand_base_to_finger_1_1"] - 28.64788975654116) < 1e-9 and abs(sd["wrist_yaw_to_hand_base"] + 14.32394487827058) < 1e-9


def test_pressure_raw_and_results(m):
    assert m.snapshot(T0)["pressure_raw"] is None
    m.on_pressure_raw([72, 0, 3, 0, 0, 0], T0)
    s = m.snapshot(T0)
    assert s["pressure_raw"] == [72, 0, 3, 0, 0, 0] and s["ctl_stale"]["raw"] is False
    for i in range(12):
        m.on_command_result("ak45", True, [1], "" if i else "NotArmed", T0 + i)
    r = m.snapshot(T0 + 20)["results"]
    assert len(r) == 8 and r[-1]["t_ago"] == 9.0 and r[0]["src"] == "ak45"


def test_host_status_passes_through(m):
    assert m.snapshot(T0)["host"] == {"can0": None, "stack": None}
    m.on_host({"exists": True, "up": True, "state": "ERROR-ACTIVE", "bitrate": 1000000, "qlen": 1000},
              {"state": "running", "pid": 7, "log": ["a"]})
    h = m.snapshot(T0)["host"]
    assert h["can0"]["up"] is True and h["stack"]["state"] == "running"


# ------------------------------------------------------------- STM not answering (spec 2026-11-29 stop-recovery)
def test_stm_lost_when_the_bus_lives_but_no_pressure_comes(m):
    assert m.snapshot(T0)["stm"] == {"lost": False, "was_lost": False}         # no bus: not the STM's fault
    m.on_can_status(0, {}, T0)
    m.on_ak45_feedback([1], [0.0], [0.0], [30], [0], [0.01], [True], T0)
    assert m.snapshot(T0)["stm"]["lost"] is True                               # never heard of it
    m.on_pressure([0.0] * 6, T0)
    assert m.snapshot(T0)["stm"]["lost"] is False
    m.on_can_status(0, {}, T0 + 2.0)
    m.on_ak45_feedback([1], [0.0], [0.0], [30], [0], [0.01], [True], T0 + 2.0)
    s = m.snapshot(T0 + 2.0)["stm"]
    assert s["lost"] is True and s["was_lost"] is False                        # late, not dead


def test_stm_that_was_dead_asks_for_an_init_with_the_servos(m):
    m.on_pressure([0.0] * 6, T0)
    m.on_pressure([0.0] * 6, T0 + 12.0)
    assert m.snapshot(T0 + 12.0)["stm"]["was_lost"] is True
    m.on_servo_init()
    assert m.snapshot(T0 + 12.0)["stm"]["was_lost"] is False


def test_init_services_connection_probe_is_not_shown_as_a_command(m):
    m.on_command_result("servo", False, [], "empty command", T0)
    m.on_command_result("servo", True, [9], "", T0)
    assert [r["sent"] for r in m.snapshot(T0)["results"]] == [[9]]


def test_calibration_text_for_the_page(m):
    assert m.snapshot(T0)["calibration"] == {"done": False, "text": ""}
    m.on_calibration({"done": True, "text": "보정됨: 왼쪽 12 mm"})
    assert m.snapshot(T0)["calibration"]["done"] is True


def test_vision_info_goes_stale(m):
    assert m.snapshot(T0)["vision_info"] is None
    m.on_vision_info({"fps": 29.7, "table_cm": 46.2}, T0)
    assert m.snapshot(T0 + 1)["vision_info"]["table_cm"] == 46.2
    assert m.snapshot(T0 + 4)["vision_info"] is None
