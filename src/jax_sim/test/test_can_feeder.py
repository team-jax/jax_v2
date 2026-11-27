"""can_feeder: sim_node's CAN output (AK45 feedback, STM pressure) sent by its own process."""
import os
import subprocess
import sys
import time

import pytest

from jax_sim.can_feeder import FEEDBACK_PERIOD, PRESSURE_PERIOD, RecordReader, Sender, pack, unpack

FB = [(0x2901, True, bytes(range(8)), 0.0), (0x2902, True, bytes(range(1, 9)), 5.0)]
PR = (0x006, False, bytes([1, 2, 3, 4, 5, 6]))


def test_pack_round_trip():
    fb, pr = unpack(pack(FB, PR))
    assert fb == FB and pr == PR
    fb, pr = unpack(pack([], None))
    assert fb == [] and pr is None


def test_pack_rejects_too_many_frames():
    with pytest.raises(ValueError):
        pack(FB * 3, PR)


def test_sender_rates_and_not_before():
    s = Sender(now=0.0)
    s.update(pack(FB, PR))
    sent = []
    t = 0.0
    while t < 1.0 - 1e-9:
        sent += [(round(t, 3),) + f for f in s.due(t)]
        t += 0.001
    fb1 = [x for x in sent if x[1] == 0x2901]
    pr = [x for x in sent if x[1] == 0x006]
    assert len(fb1) == round(1.0 / FEEDBACK_PERIOD) and len(pr) == round(1.0 / PRESSURE_PERIOD)
    assert all(x[2] is True for x in fb1) and all(x[2] is False for x in pr)
    assert not [x for x in sent if x[1] == 0x2902]           # silent before its not_before (booting)
    assert [f[0] for f in s.due(5.0)].count(0x2902) == 1


def test_sender_sends_nothing_without_a_record():
    s = Sender(now=0.0)
    assert s.due(0.0) == [] and s.due(0.5) == []


def test_sender_late_wakeup_catches_up_at_most_two_rounds():
    """Same schedule rule sim_node's CAN thread had: next = max(next + period, now - period)."""
    s = Sender(now=0.0)
    s.update(pack(FB[:1], None))
    assert len(s.due(0.0)) == 1
    assert len(s.due(0.5)) == 1                               # 0.5 s late: one round now ...
    assert len(s.due(0.501)) == 1                             # ... two catch-up rounds ...
    assert len(s.due(0.502)) == 1
    assert s.due(0.503) == []                                 # ... then back on the 50 Hz grid
    assert len(s.due(0.521)) == 1


def test_record_reader_returns_latest_and_detects_eof():
    r, w = os.pipe()
    reader = RecordReader(r)
    assert reader.latest() is None
    a, b = pack(FB[:1], None), pack(FB, PR)
    os.write(w, a + b + b[:10])                               # two records and part of a third
    assert reader.latest() == b
    os.write(w, b[10:])
    assert reader.latest() == b
    os.close(w)
    with pytest.raises(EOFError):
        reader.latest()
    os.close(r)


@pytest.mark.skipif(not os.path.exists("/sys/class/net/vcan0"), reason="vcan0 not present")
def test_feeder_process_sends_latest_record_and_exits_on_close():
    import can
    r, w = os.pipe()
    os.write(w, pack(FB[:1], PR))
    p = subprocess.Popen([sys.executable, "-m", "jax_sim.can_feeder", "vcan0", str(r)], pass_fds=(r,))
    os.close(r)
    try:
        with can.Bus(interface="socketcan", channel="vcan0") as b:
            t0, got = time.monotonic(), []
            while time.monotonic() - t0 < 1.0:
                m = b.recv(0.05)
                if m is not None:
                    got.append((m.arbitration_id, m.is_extended_id, bytes(m.data)))
        assert 45 <= got.count(FB[0][:3]) <= 55, got.count(FB[0][:3])
        assert 8 <= got.count(PR) <= 12, got.count(PR)
        os.close(w)
        w = None
        assert p.wait(timeout=2.0) == 0
    finally:
        if w is not None:
            os.close(w)
        if p.poll() is None:
            p.kill()
            p.wait()
