"""jax_vision.check: the per-frame measurements on synthetic frames, and what camera_check makes of them."""
import cv2
import numpy as np
import pytest
from sensor_msgs.msg import Image

from jax_vision import check, tilt
from jax_vision.check import FAIL, INFO, NA, PASS, WARN, Collected, Config, MarkerSpec, Stream
from jax_vision.vision_node import depth_to_mm, image_to_gray
from synth import K, REF, T_BASE_OPT, render_scene

SPEC = MarkerSpec()


def scene(marker_id=0, height_m=0.050):
    """(gray, depth_mm): the synthetic cube (synth renders the plane of its top) standing height_m over a table."""
    gray, top = render_scene([(REF, 0.0, marker_id)])
    up, t = T_BASE_OPT[2, :3], T_BASE_OPT[:3, 3]
    h, w = gray.shape
    u, v = np.meshgrid(np.arange(w, dtype=float), np.arange(h, dtype=float))
    rays = np.stack([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], np.ones_like(u)], axis=-1)
    table_z = REF[2] + 0.025 + 0.005 - height_m
    den = rays @ up
    table = np.where(den < -1e-6, (table_z - t[2]) / np.minimum(den, -1e-6), 0.0)
    corners, why = check.find_marker(gray, MarkerSpec(marker_id=marker_id))
    assert corners is not None, why
    face = check._quad_mask(gray.shape, corners, corners.mean(axis=0), 1.25)          # the cube's top, 50 mm of 40
    table[(table < 0.2) | (table > 3.0)] = 0.0
    return gray, np.where(face, top, np.round(table * 1000.0)).astype(np.uint16)


@pytest.fixture(scope="module")
def frame():
    return scene()


def test_marker_is_measured_in_the_camera_frame(frame):
    gray, mm = frame
    m = check.measure_marker(gray, mm, K, SPEC)
    assert m.reason == "" and 20 < m.side_px < 60
    assert m.depth_fraction == 1.0
    assert m.side_m == pytest.approx(0.040, rel=0.05)
    top = np.linalg.inv(T_BASE_OPT) @ np.append([-(REF[1] - 0.01), REF[0], REF[2] + 0.025 + 0.005], 1.0)
    assert m.centre_m == pytest.approx(top[:3], abs=0.003)
    up, ray = T_BASE_OPT[2, :3], top[:3] / np.linalg.norm(top[:3])
    assert m.view_deg == pytest.approx(tilt.angle_deg(-ray, up), abs=1.0)


def test_tilt_and_marker_height_over_the_table(frame):
    gray, mm = frame
    m = check.measure_marker(gray, mm, K, SPEC)
    t, why = check.measure_tilt(mm, K, m.centre_m)
    assert t is not None, why
    assert tilt.angle_deg(t.up, T_BASE_OPT[2, :3]) < 0.1
    assert t.marker_over_m == pytest.approx(0.050, abs=0.002)
    assert (t.pitch_deg, t.roll_deg) == pytest.approx(tilt.pitch_roll(T_BASE_OPT[2, :3]), abs=0.1)


def test_no_marker_no_depth(frame):
    gray, mm = frame
    assert check.measure_marker(np.zeros_like(gray), mm, K, SPEC).reason == "marker not seen"
    m = check.measure_marker(gray, np.zeros_like(mm), K, SPEC)
    assert m.reason == "" and m.depth_fraction == 0.0 and m.side_m is None and m.view_deg is None


def test_scan_names_the_dictionary_and_id():
    gray, _ = scene(marker_id=1)
    assert check.scan_dictionaries(gray) >= {("DICT_4X4_50", 1)}
    assert ("DICT_4X4_1000", 1) not in check.scan_dictionaries(gray)                  # the same marker, named once
    img = np.full((200, 200), 255, np.uint8)
    img[50:150, 50:150] = cv2.aruco.drawMarker(cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_6X6_1000), 7, 100)
    assert ("DICT_6X6_1000", 7) in check.scan_dictionaries(img)


def test_encodings_are_vision_nodes():
    for enc in check.COLOR_ENCODINGS:
        n = 1 if enc == "mono8" else 3
        image_to_gray(Image(height=2, width=2, step=2 * n, encoding=enc, data=bytes(4 * n)))
    for enc in check.DEPTH_ENCODINGS:
        depth_to_mm(Image(height=2, width=2, step=4, encoding=enc, data=bytes(8)))


# ------------------------------------------------------------------------------------------ judgement
def stream(topic, n, enc=None, frame=check.OPTICAL_FRAME, size=(848, 480)):
    s = Stream(topic)
    for i in range(n):
        s.add(frame, size, enc, i / 30.0)
    return s


def good(frame, **over):
    gray, mm = frame
    m = check.measure_marker(gray, mm, K, SPEC)
    t, _ = check.measure_tilt(mm, K, m.centre_m)
    T_screw = np.eye(4)
    T_screw[:3, :3] = T_BASE_OPT[:3, :3] @ tilt.R_BODY_OPT.T
    c = Collected(10.0, color=stream("c", 300, "rgb8"), depth=stream("d", 298, "16UC1"), info=stream("i", 300),
                  n_pairs=297, n_same_size=297, n_examined=297, K=K, D=(0.0,) * 5, distortion_model="plumb_bob",
                  depth_shares=[0.9] * 297, depth_medians=[0.7] * 297, depth_ranges=[(0.5, 1.1)] * 297,
                  markers=[m] * 297, tilts=[t] * 20,
                  device={"name": "Intel_RealSense_D415", "serial": "1", "firmware": "5", "usb_type": "3.2",
                          "sensors": "Stereo_Module,RGB_Camera"},
                  profiles={"color": "848,480,30", "depth": "848x480x30"},
                  cube_n=297, cube_valid=297, T_base_opt=T_BASE_OPT.copy(), T_base_screw=T_screw)
    for k, v in over.items():
        setattr(c, k, v)
    return c


def rows(c, cfg=Config()):
    return {i.name: i for i in check.evaluate(c, cfg)}


def status(c, cfg=Config()):
    return {k: v.status for k, v in rows(c, cfg).items()}


def code(c, cfg=Config()):
    return check.exit_code(check.evaluate(c, cfg))


def test_everything_good_passes(frame):
    c = good(frame)
    s = status(c)
    assert {k for k, v in s.items() if v not in (PASS, INFO)} == {"tilt (imu)"}, check.table(check.evaluate(c, Config()))
    assert s["tilt (imu)"] == NA and "no IMU on this device" in rows(c)["tilt (imu)"].detail
    assert code(c) == 0
    line, note = check.correction(c, Config())
    assert line.startswith("camera_mount:=custom camera_parent:=base_link camera_xyz:=") and note == ""


def test_the_simulator_never_passes_the_device_rows(frame):
    c = good(frame, simulator=True, device=None, profiles={})
    s = status(c)
    assert [s[k] for k in ("device", "usb", "imu", "profile", "tilt (imu)")] == [NA] * 5
    assert s["marker"] == PASS and s["tilt (depth)"] == PASS and code(c) == 1


def test_usb2_warns_and_a_fallen_back_profile_is_visible(frame):
    c = good(frame, device=dict(good(frame).device, usb_type="2.1"),
             profiles={"color": "640x480x15", "depth": "640x480x15"})
    r = rows(c)
    assert r["usb"].status == WARN and "USB 2.1" in r["usb"].detail
    assert r["profile"].status == WARN and "asked 848,480,30, opened 640x480x15" in r["profile"].detail
    assert code(c) == 0                                                              # the rate is the requirement
    c.profiles = {"color": "640,480,30", "depth": "640x480x30"}
    for s in (c.color, c.depth, c.info):
        s.sizes = {(640, 480): s.n}
        s.sizes = type(Stream("x").sizes)(s.sizes)
    asked = Config(color_profile="640,480,30", depth_profile="640,480,30")
    assert rows(c, asked)["profile"].status == PASS


@pytest.mark.parametrize("n,expect", [(250, PASS), (222, FAIL), (0, FAIL)])
def test_rate_is_required(frame, n, expect):
    c = good(frame, depth=stream("d", n, "16UC1"))
    assert status(c)["aligned depth"] == expect and code(c) == (0 if expect == PASS else 1)
    if n:
        assert "gaps p95 33 max 33 ms" in rows(c)["aligned depth"].detail


def test_frame_id_encoding_and_size(frame):
    assert status(good(frame, color=stream("c", 300, "rgb8", frame="color")))["colour"] == FAIL
    assert status(good(frame, color=stream("c", 300, "yuyv")))["colour"] == FAIL
    assert status(good(frame, depth=stream("d", 300, "32FC1")))["aligned depth"] == FAIL
    assert status(good(frame, n_same_size=0))["sizes"] == FAIL
    assert status(good(frame, K=None))["intrinsics"] == NA
    assert status(good(frame, K=np.diag([5000.0, 5000.0, 1.0])))["intrinsics"] == FAIL
    r = rows(good(frame, D=(0.1, -0.2, 0.0, 0.0, 0.0)))
    assert r["intrinsics"].status == WARN and "distortion plumb_bob" in r["intrinsics"].detail
    assert status(good(frame, depth_shares=[0.4] * 10))["depth"] == FAIL


def test_another_id_is_named(frame):
    c = good(frame, markers=[check.Marker("marker not seen")] * 297, tilts=[], n_scanned=10)
    c.scan.update({("DICT_4X4_50", 1): 10, ("DICT_5X5_1000", 400): 1})
    r = rows(c)
    assert r["marker"].status == FAIL and "configured ID 0 not seen, ID 1 of DICT_4X4_50 seen instead in 10/10" in r["marker"].detail
    assert [r[k].status for k in ("marker depth", "marker side", "marker height", "tilt (depth)")] == [NA] * 4
    assert code(c) == 1 and check.correction(c, Config())[0] is None
    c.scan.clear()
    c.scan.update({("DICT_4X4_50", 17): 1})
    assert "likely a false decode" in rows(c)["marker"].detail and "seen instead" not in rows(c)["marker"].detail


def test_wrong_printed_size_shows(frame):
    for size, expect in ((0.040, PASS), (0.046, WARN), (0.060, FAIL)):
        assert status(good(frame), Config(MarkerSpec(size_m=size)))["marker side"] == expect


def test_a_marker_on_a_wall_is_no_table(frame):
    """A marker flat on the plane (0 mm, not the cube's 50): height fails, and the plane does not count as the table."""
    flat = check.Tilt(**dict(vars(good(frame).tilts[0]), marker_over_m=0.001))
    c = good(frame, tilts=[flat] * 20)
    r = rows(c)
    assert r["marker height"].status == FAIL and r["tilt (depth)"].status == NA
    assert "not confirmed as the table" in r["tilt (depth)"].detail and check.correction(c, Config())[0] is None
    assert code(c) == 1
    assert status(c, Config(marker_height_m=0.0))["tilt (depth)"] == PASS            # a sheet on the table: said so


def test_a_plane_without_the_marker_is_not_the_table(frame):
    alone = check.Tilt(**dict(vars(good(frame).tilts[0]), marker_over_m=None))
    c = good(frame, tilts=[alone] * 18 + good(frame).tilts[:2])                       # two (false) decodes in twenty
    assert status(c)["tilt (depth)"] == NA and check.correction(c, Config())[0] is None


def test_tilt_against_tf_and_spread(frame):
    c = good(frame)
    off = np.eye(4)
    off[:3, :3] = tilt.rpy_matrix(np.radians(5.0), 0.0, 0.0)                          # about the image x axis: pitch
    c.T_base_opt = T_BASE_OPT @ off
    r = rows(c)
    assert r["tilt vs TF"].status == WARN and code(c) == 0
    assert float(r["tilt vs TF"].detail.rsplit("(", 1)[1].split()[0]) == pytest.approx(5.0, abs=0.05)
    assert status(good(frame, T_base_opt=None))["tilt vs TF"] == NA
    moving = [check.Tilt(**dict(vars(c.tilts[0]), pitch_deg=c.tilts[0].pitch_deg + d)) for d in (-2, 0, 2, -1, 1)]
    assert status(good(frame, tilts=moving))["tilt (depth)"] == WARN
    line, why = check.correction(good(frame, tilts=moving), Config())                # hand-held: no mount line
    assert line is None and "the camera moved" in why


def test_imu_is_never_claimed(frame):
    c = good(frame, device=dict(good(frame).device, sensors="Stereo_Module,RGB_Camera,Motion_Module"))
    r = rows(c)
    assert r["tilt (imu)"].status == NA and "camera_check does not read it" in r["tilt (imu)"].detail
    assert "depth plane" in r["tilt source"].detail


def test_the_nodes_own_words(frame):
    """valid=false alone does not say whether the node saw the marker: its log does."""
    assert "it saw none" in rows(good(frame, cube_valid=0))["/vision/cube"].detail
    said = ["cube not valid: marker too high: 410 mm over the table, maximum 300 mm"]
    d = rows(good(frame, node_marker="DICT_4X4_50 id 1"))["/vision/cube"].detail
    assert "looks for DICT_4X4_50 id 1 (NOT what this tool looks for)" in d
    d = rows(good(frame, cube_valid=0, cube_said=said))["/vision/cube"]
    assert d.status == INFO and said[0] in d.detail and "saw none" not in d.detail


def test_the_report_says_where_the_frames_came_from(frame):
    """A run without a device, or on the simulator, is never labelled as the camera."""
    import json
    from jax_vision.camera_check import report
    cfg = Config()

    def source(c):
        r = report(c, cfg, check.evaluate(c, cfg), *check.correction(c, cfg))
        return json.loads(json.dumps(r))["source"]
    assert source(good(frame)) == "camera Intel_RealSense_D415 serial 1"
    assert source(good(frame, simulator=True, device=None)) == "simulator"
    assert source(good(frame, device=None)).startswith("no camera") and source(Collected(10.0)).startswith("no camera")


def test_nothing_arrived():
    c = Collected(10.0, device_why="no answer from /camera/camera/device_info: rs-enumerate-devices: No device detected.")
    s = status(c)
    assert s["device"] == NA and s["colour"] == FAIL and s["pairs"] == FAIL and s["marker"] == NA and code(c) == 1
    assert "No device detected" in rows(c)["device"].detail
