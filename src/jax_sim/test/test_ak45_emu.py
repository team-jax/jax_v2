import math
import struct

from jax_sim.ak45_emu import Ak45Emulator

J1 = "shoulder_pitch_to_shoulder_roll"
ALL0 = {"shoulder_pitch_to_shoulder_roll": 0.0, "shoulder_roll_to_shoulder_yaw": 0.0,
        "shoulder_yaw_to_upper_arm": 0.0, "upper_arm_to_under_arm": 0.0}


def cmd(motor, deg):
    return (0x400 | motor, True, struct.pack(">i", round(deg * 10000)))


def emu(table, offsets=None):
    return Ak45Emulator(table, offsets or {1: 30.0, 2: 0.0, 3: 0.0, 4: 0.0})


def run(e, t0, t1, q=ALL0, dt=0.01):
    t = t0
    while t < t1 - 1e-9:
        t += dt
        e.step(dt, t, q)
    return t


def test_offset_and_sign(table):
    e = emu(table)
    e.on_frame(*cmd(1, 40.0), now=0.0)
    run(e, 0.0, 0.3)
    assert abs(e.targets()[J1] - math.radians(10)) < 1e-6


def test_never_commanded_is_limp(table):
    e = emu(table)
    run(e, 0.0, 0.1)
    assert all(v is None for v in e.targets().values())
    assert set(e.targets()) == set(ALL0)


def test_slew_1_rad_s(table):
    e = emu(table, {1: 0.0, 2: 0.0, 3: 0.0, 4: 0.0})
    e.on_frame(*cmd(4, 90.0), now=0.0)
    t = 0.0
    for _ in range(50):
        t += 0.01
        e.on_frame(*cmd(4, 90.0), now=t)      # keep commanding (like can_node resend)
        e.step(0.01, t, ALL0)
    assert abs(e.targets()["upper_arm_to_under_arm"] - 0.5) < 0.01


def test_hold_timeout(table):
    e = emu(table)
    e.on_frame(*cmd(1, 30.0), now=0.0)
    e.step(0.01, 0.49, ALL0)
    assert e.targets()[J1] is not None
    e.step(0.01, 0.51, ALL0)
    assert e.targets()[J1] is None


def test_bad_frames_ignored(table):
    e = emu(table)
    e.on_frame(0x401, True, b"\x00\x00\x00", now=0.0)                    # len 3
    e.on_frame(*cmd(1, 400.0), now=0.0)                                   # > 360
    e.on_frame(0x401, False, struct.pack(">i", 100000), now=0.0)          # standard frame
    e.on_frame(*cmd(5, 10.0), now=0.0)                                    # unknown motor
    e.step(0.01, 0.01, ALL0)
    assert all(v is None for v in e.targets().values())


def test_feedback_bytes(table):
    e = emu(table)
    q = dict(ALL0, **{J1: math.radians(10)})
    frames = {f[0]: f for f in e.feedback_frames(q, {k: 0.0 for k in ALL0}, {k: 0.0 for k in ALL0})}
    assert set(frames) == {0x2901, 0x2902, 0x2903, 0x2904}
    arb, ext, data = frames[0x2901]
    assert ext is True and len(data) == 8
    assert data[0:2] == (400).to_bytes(2, "big", signed=True)
    assert data[6] == 30 and data[7] == 0


def test_joint_limit_clamps_target(table):
    e = emu(table, {1: 0.0, 2: 0.0, 3: 0.0, 4: 0.0})
    # joint 80 deg (past the AK45_2 limit 0..50 deg), as a motor angle: the table's sign applies (AK45_2 is -1)
    e.on_frame(*cmd(2, table.by_motor("ak45", 2).sign * 80.0), now=0.0)
    q = dict(ALL0, shoulder_roll_to_shoulder_yaw=math.radians(50))
    e.step(0.01, 0.01, q)
    assert abs(e.targets()["shoulder_roll_to_shoulder_yaw"] - math.radians(50)) < 1e-9


def test_silence_and_power_cycle(table):
    e = emu(table)
    e.set_fault(2, "silence")
    ids = {f[0] for f in e.feedback_frames(ALL0, ALL0, ALL0)}
    assert 0x2902 not in ids and 0x2901 in ids
    e.on_frame(*cmd(1, 30.0), now=0.0)
    e.step(0.01, 0.01, ALL0)
    e.power_cycle(1, 77.0)
    assert e.targets()[J1] is None and e.offsets_deg[1] == 77.0


def test_fault_values_validated(table):
    import pytest
    e = emu(table)
    for kind, v in (("temp", 130), ("temp", -129), ("error", 256), ("error", -1), ("temp", float("inf")), ("error", float("nan"))):
        with pytest.raises(ValueError):
            e.set_fault(1, kind, v)
    e.set_fault(1, "temp", 127)
    e.set_fault(1, "error", 255)
    assert len(e.feedback_frames(ALL0, ALL0, ALL0)) == 4      # still packs


def test_power_cycle_clears_faults(table):
    e = emu(table)
    e.set_fault(2, "silence")
    e.set_fault(2, "error", 7)
    e.power_cycle(2, 10.0)
    frames = {f[0]: f for f in e.feedback_frames(ALL0, ALL0, ALL0)}
    assert 0x2902 in frames and frames[0x2902][2][7] == 0
