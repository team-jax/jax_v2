"""sim_node's CAN output (AK45 feedback 0x2901-0x2904 at 50 Hz, STM pressure 0x006 every 100 ms), sent by its
own process. No ROS, no MuJoCo.

Why a process: every thread of sim_node shares one GIL with rclpy. When a stack's worth of nodes joined DDS at
once, one camera publish() blocked inside DDS for 0.3-0.7 s holding the GIL, and with it the CAN thread: the AK45
feedback stopped, can_node blocked the motors (> 200 ms without feedback) and /init refused. Here nothing in
sim_node can delay the frames: sim_node pushes the frames it wants sent (one fixed-size record per physics step)
into a pipe; this process sends the latest record on its own wall-clock schedule, the rule sim_node's CAN thread
had (next = max(next + period, now - period)). It stops when the pipe closes (sim_node exited or died).

usage: python3 -m jax_sim.can_feeder <can interface> <pipe read fd>
"""
import os
import signal
import socket
import struct
import sys
import time

FEEDBACK_PERIOD = 0.02          # AK45 feedback 50 Hz
PRESSURE_PERIOD = 0.1           # STM pressure frame every 100 ms
MAX_FEEDBACK = 4

_FB = "I?B8sd"                  # arbitration id, extended, length, data, not before (monotonic s)
_PR = "?I?B8s"                  # present, arbitration id, extended, length, data
_RECORD = struct.Struct("<B" + _FB * MAX_FEEDBACK + _PR)
RECORD_SIZE = _RECORD.size      # far below PIPE_BUF: each write reaches the reader whole


def pack(feedback, pressure) -> bytes:
    """feedback: [(arb_id, extended, data, not_before)], each sent every FEEDBACK_PERIOD once the monotonic clock
    reaches not_before (a booting AK45 is silent); a motor without an entry sends nothing (fault "silence").
    pressure: (arb_id, extended, data) sent every PRESSURE_PERIOD, or None."""
    if len(feedback) > MAX_FEEDBACK:
        raise ValueError(f"at most {MAX_FEEDBACK} feedback frames, got {len(feedback)}")
    vals = [len(feedback)]
    for k in range(MAX_FEEDBACK):
        arb, ext, data, nb = feedback[k] if k < len(feedback) else (0, False, b"", 0.0)
        vals += [arb, ext, len(data), bytes(data), float(nb)]
    arb, ext, data = pressure if pressure is not None else (0, False, b"")
    vals += [pressure is not None, arb, ext, len(data), bytes(data)]
    return _RECORD.pack(*vals)


def unpack(rec: bytes):
    """(feedback, pressure) as given to pack()."""
    v = _RECORD.unpack(rec)
    n, fb = v[0], []
    for k in range(n):
        arb, ext, length, data, nb = v[1 + 5 * k:6 + 5 * k]
        fb.append((arb, ext, data[:length], nb))
    present, arb, ext, length, data = v[1 + 5 * MAX_FEEDBACK:]
    return fb, ((arb, ext, data[:length]) if present else None)


class Sender:
    """Which frames are due when, from the latest record."""

    def __init__(self, now: float):
        self.next_fb = self.next_pr = now
        self._fb, self._pr = [], None
        self._have = False

    def update(self, rec: bytes) -> None:
        self._fb, self._pr = unpack(rec)
        self._have = True

    def due(self, now: float) -> list:
        out = []
        if now >= self.next_fb:
            self.next_fb = max(self.next_fb + FEEDBACK_PERIOD, now - FEEDBACK_PERIOD)
            out += [(arb, ext, data) for arb, ext, data, nb in self._fb if nb <= now]
        if now >= self.next_pr:
            self.next_pr = max(self.next_pr + PRESSURE_PERIOD, now - PRESSURE_PERIOD)
            if self._pr is not None:
                out.append(self._pr)
        return out if self._have else []

    def next_wakeup(self) -> float:
        return min(self.next_fb, self.next_pr)


class RecordReader:
    """Non-blocking reader of whole records from the pipe; keeps a partial record for the next call."""

    def __init__(self, fd: int):
        self._fd = fd
        self._buf = b""
        os.set_blocking(fd, False)

    def latest(self):
        """The newest complete record, None if none arrived; EOFError once the writer has closed."""
        while True:
            try:
                chunk = os.read(self._fd, 65536)
            except BlockingIOError:
                break
            if not chunk:
                raise EOFError("sim_node closed the pipe")
            self._buf += chunk
        n = len(self._buf) // RECORD_SIZE
        if n == 0:
            return None
        rec = self._buf[(n - 1) * RECORD_SIZE:n * RECORD_SIZE]
        self._buf = self._buf[n * RECORD_SIZE:]
        return rec


def _open_can(iface: str) -> socket.socket:
    s = socket.socket(socket.AF_CAN, socket.SOCK_RAW, socket.CAN_RAW)
    s.setsockopt(socket.SOL_CAN_RAW, socket.CAN_RAW_FILTER, b"")       # send only: receive nothing
    s.bind((iface,))
    return s


def _frame(arb: int, ext: bool, data: bytes) -> bytes:
    can_id = (arb & socket.CAN_EFF_MASK) | socket.CAN_EFF_FLAG if ext else arb & socket.CAN_SFF_MASK
    return struct.pack("=IB3x8s", can_id, len(data), bytes(data))


def main(argv=None) -> int:
    argv = sys.argv if argv is None else argv
    iface, fd = argv[1], int(argv[2])
    signal.signal(signal.SIGINT, signal.SIG_IGN)     # Ctrl-C reaches the whole process group: sim_node stops us
    sock = _open_can(iface)
    reader = RecordReader(fd)
    sender = Sender(time.monotonic())
    last_err = 0.0
    while True:
        try:
            rec = reader.latest()
        except EOFError:
            return 0
        if rec is not None:
            sender.update(rec)
        now = time.monotonic()
        for arb, ext, data in sender.due(now):
            try:
                sock.send(_frame(arb, ext, data))
            except OSError as e:                     # e.g. ENOBUFS, interface down: keep the schedule, say why
                if now - last_err > 5.0:
                    print(f"[sim_node can_feeder] CAN send failed: {e}", file=sys.stderr, flush=True)
                    last_err = now
        time.sleep(max(0.0, sender.next_wakeup() - time.monotonic()))


if __name__ == "__main__":
    sys.exit(main())
