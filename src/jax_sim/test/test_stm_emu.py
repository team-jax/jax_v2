import math

from jax_sim.stm_emu import StmEmulator


def test_stm_servo_frames(table):
    s = StmEmulator(table)
    assert len(s.targets()) == 10 and all(v == 0.0 for v in s.targets().values())
    s.on_frame(0x005, False, bytes.fromhex("090384"))     # W_PITCH 90 deg -> joint 0
    s.on_frame(0x005, False, bytes.fromhex("0003E8"))     # F1_1 100 deg -> joint +10
    assert s.targets()["under_arm_to_wrist_pitch"] == 0.0
    assert abs(s.targets()["hand_base_to_finger_1_1"] - math.radians(10)) < 1e-9
    before = dict(s.targets())
    s.on_frame(0x005, False, bytes([10, 0x03, 0x84]))     # id 10
    s.on_frame(0x005, False, bytes([1, 0x07, 0x09]))      # 1801
    s.on_frame(0x005, True, bytes.fromhex("0103E8"))      # extended
    s.on_frame(0x005, False, bytes.fromhex("0103"))       # len 2
    assert s.targets() == before


def test_stm_pressure_frame(table):
    s = StmEmulator(table)
    assert s.pressure_frame([0, 1.0, 2.0, 50.0, 0, 0]) == (0x006, False, bytes([0, 119, 140, 204, 0, 0]))
