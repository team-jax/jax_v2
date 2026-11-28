"""web_node helpers without a ROS graph (plan 8 Task 5 live-check findings)."""
import math

import numpy as np
from rclpy.executors import ExternalShutdownException
from sensor_msgs.msg import Image

from jax_web.web_node import cancel_outcome, fit, image_to_bgr, json_safe, spin_resilient


class Log:
    def __init__(self):
        self.errors = []

    def error(self, msg, **_):
        self.errors.append(msg)


class FakeExecutor:
    def __init__(self, outcomes):
        self.outcomes, self.calls = list(outcomes), 0

    def spin(self):
        self.calls += 1
        o = self.outcomes.pop(0)
        if o is not None:
            raise o


def test_spin_survives_a_failing_callback():
    ex, log = FakeExecutor([TypeError("bad callback"), ValueError("again"), None]), Log()
    spin_resilient(ex, log)
    assert ex.calls == 3 and len(log.errors) == 2 and "bad callback" in log.errors[0]


def test_spin_ends_on_external_shutdown():
    ex, log = FakeExecutor([ExternalShutdownException()]), Log()
    spin_resilient(ex, log)
    assert ex.calls == 1 and log.errors == []


def test_spin_quiet_while_stopping():
    """rclpy's Executor.shutdown() destroys its guard condition under the spinning thread: not a callback error."""
    import threading
    stopping = threading.Event()
    stopping.set()
    ex, log = FakeExecutor([RuntimeError("cannot use Destroyable because destruction was requested")]), Log()
    spin_resilient(ex, log, stopping)
    assert ex.calls == 1 and log.errors == []


def test_json_safe_replaces_non_finite():
    assert json_safe({"a": [1.0, math.nan], "b": {"c": math.inf}, "d": "x"}) == {"a": [1.0, None], "b": {"c": None},
                                                                                  "d": "x"}


def test_image_to_bgr_and_fit():
    m = Image(height=2, width=3, encoding="rgb8", step=12)            # 3 padding bytes per row
    rows = [bytes([10, 20, 30] * 3 + [0, 0, 0]), bytes([40, 50, 60] * 3 + [0, 0, 0])]
    m.data = b"".join(rows)
    img = image_to_bgr(m)
    assert img.shape == (2, 3, 3) and list(img[0, 0]) == [30, 20, 10] and list(img[1, 2]) == [60, 50, 40]
    assert image_to_bgr(Image(height=2, width=3, encoding="16UC1", step=6, data=bytes(12))) is None
    assert image_to_bgr(Image(height=2, width=3, encoding="rgb8", step=9, data=bytes(9))) is None   # short
    assert fit(848, 480) == (636, 360) and fit(1280, 720) == (640, 360) and fit(640, 480) == (480, 360)
    assert isinstance(np.zeros(1), np.ndarray)


def test_cancel_outcome_releases_a_goal_the_server_no_longer_has():
    """CancelGoal answers (action_msgs): a restarted robot_service does not know the goal -> 취소 frees 잡기."""
    assert cancel_outcome(0, 1) == (True, "canceling", False)
    ok, msg, release = cancel_outcome(2, 0)                   # ERROR_UNKNOWN_GOAL_ID
    assert not ok and release and "released" in msg
    ok, msg, release = cancel_outcome(3, 0)                   # ERROR_GOAL_TERMINATED (result lost)
    assert not ok and release
    assert cancel_outcome(1, 0) == (False, "cancel refused", False)   # ERROR_REJECTED: goal still runs
