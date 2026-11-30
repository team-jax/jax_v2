"""init_service decisions, pure Python (docs/ARCHITECTURE.md §5.4, plan 3 Global Constraints)."""
import math
from dataclasses import dataclass, field

import numpy as np

from jax_common.joints import ak45_joint_deg

HOLD_SLACK_DEG = 0.5              # feedback resolution 0.1 deg: a joint this little outside its limit is at the limit
HANGING_DEG = 5.0
ZERO_NEAR_DEG = (10.0, 10.0, 20.0, 10.0)      # a limp AK45 1-4 this near its zero hangs: measured again (3: nothing turns it back)
MIN_SAMPLES = 20                  # 1.0 s window at 50 Hz feedback
FRESH_S = 0.1
MAX_TEMP_C = 100                  # 사용자 결정 2026-11-28 (60 → 100, can_node max_temperature_c 와 같게). ARCHITECTURE §9 #17
STILL_RANGE_DEG = 0.2
STILL_ERPM = 100.0
SHOULDER_Z_BASE = 1.2125          # shoulder pitch axis in base_link (URDF_1109)
TABLE_Z_BAND = (0.4, 1.1)         # base_link z kept when looking for the table (drops floor, stand top)
BIN_M = 0.005
MIN_TABLE_FRACTION = 0.10
KEEP_BLOCKS = ("None", "Released")          # feedback continuous since the last arm: preset still valid (Released and
                                            # hanging: measured again all the same)
MEASURE_BLOCKS = ("NotArmed", "NeedsRearm")  # never armed / rebooted since: measure a new preset


def hold_targets(joints, position_deg, presets):
    """(rad for AK45 1-4 to hold where they are, "") or (None, reason). AK45_2 hangs at its limit 0: 0.1 deg of feedback
    below it made the hold command, and /init after /can/arm, fail."""
    out = []
    for j, p, off in zip(joints, position_deg, presets):
        q = ak45_joint_deg(j, p, off)
        lo, hi = j.limit_deg
        over = max(lo - q, q - hi)
        if over > HOLD_SLACK_DEG:
            return None, f"{j.name} at {q:.1f} deg is {over:.1f} deg outside its limit [{lo:g}, {hi:g}]"
        out.append(float(np.radians(min(max(q, lo), hi))))
    return out, ""


def at_hanging(q_rad):
    """The arm (AK45 1-4, rad) hangs: the servos may jump to their start pose."""
    return all(abs(q) <= math.radians(HANGING_DEG) for q in q_rad)


@dataclass
class Sample:
    position_deg: list = field(default_factory=list)
    speed_erpm: list = field(default_factory=list)
    age_s: list = field(default_factory=list)
    error: list = field(default_factory=list)
    temperature_c: list = field(default_factory=list)


def analyze_window(samples):
    """(mean position of motors 1-4, "") if the arm is still and healthy, else (None, reason)."""
    if len(samples) < MIN_SAMPLES:
        return None, f"too few feedback samples ({len(samples)} < {MIN_SAMPLES})"
    for m in range(4):
        if any(not s.age_s[m] < FRESH_S for s in samples):
            return None, f"motor {m + 1}: no feedback"
        errs = [s.error[m] for s in samples if s.error[m] != 0]
        if errs:
            return None, f"motor {m + 1}: error {errs[0]}"
        temps = [s.temperature_c[m] for s in samples if s.temperature_c[m] >= MAX_TEMP_C]
        if temps:
            return None, f"motor {m + 1}: temperature {temps[0]}"
    for m in range(4):
        p = [s.position_deg[m] for s in samples]
        if max(p) - min(p) >= STILL_RANGE_DEG or any(abs(s.speed_erpm[m]) >= STILL_ERPM for s in samples):
            return None, f"motor {m + 1}: moving"
    return [float(np.mean([s.position_deg[m] for s in samples])) for m in range(4)], ""


def effective_blocks(kv):
    """motor -> Block string from /can/status values. An e-stopped motor reports its hold state
    (ak45_<id>_hold), which still shows a reboot (NeedsRearm) that "EStop" hides."""
    out = {}
    for m in (1, 2, 3, 4):
        b = kv.get(f"ak45_{m}", "NoFeedback")
        out[m] = kv.get(f"ak45_{m}_hold", "unknown hold state") if b == "EStop" else b
    return out


def _all_within(status, blocks, old, measured, limits):
    ms = [m for m in (1, 2, 3, 4) if status.get(m) in blocks]
    return bool(ms) and measured is not None and all(
        old is not None and m in old and abs(measured[m - 1] - old[m]) <= limits[m - 1] for m in ms)


def let_go(status, old, measured):
    """The motors hold the arm where it hangs: /init may let it go to measure the zeros again."""
    return (all(status.get(m) in KEEP_BLOCKS + MEASURE_BLOCKS for m in (1, 2, 3, 4))
            and _all_within(status, ("None",), old, measured, [HANGING_DEG] * 4))


def plan_presets(status, old, measured):
    """(presets for motors 1-4, motors measured anew, reason). status: motor -> effective Block string."""
    for m in (1, 2, 3, 4):
        b = status.get(m, "NoFeedback")
        if b not in KEEP_BLOCKS + MEASURE_BLOCKS:
            return None, [], f"motor {m}: {b}"
    out, new = [], []
    hangs = _all_within(status, ("Released",), old, measured, ZERO_NEAR_DEG)      # one joint far off: the arm lies somewhere
    for m in (1, 2, 3, 4):
        if status[m] in KEEP_BLOCKS and not (hangs and status[m] == "Released"):
            if old is None or m not in old:
                # can_node holds this motor with a preset set before this init_service started: the arm is
                # not necessarily at robot 0, so measuring now would give a wrong preset
                return None, [], (f"motor {m} is armed with a preset this init_service does not know "
                                  "(it restarted?); e-stop and power-cycle the motors, or restart can_node")
            out.append(old[m])
            continue
        if measured is None:
            return None, [], f"motor {m} needs a new preset but the arm is not still"
        out.append(measured[m - 1])
        new.append(m)
    return out, new, ""


def table_d_from_depth(depth_mm, K, T_base_optical, step=4):
    """Shoulder axis -> table top (m) from an aligned depth image. (None, reason) if no table is seen."""
    d = np.asarray(depth_mm)[::step, ::step].astype(np.float64) / 1000.0
    h, w = d.shape
    v, u = np.mgrid[0:h, 0:w]
    u, v = u * step, v * step
    ok = d > 0
    n_valid = int(ok.sum())
    if n_valid == 0:
        return None, "table not seen (no depth)"
    z = d[ok]
    p = np.stack([(u[ok] - K[0, 2]) * z / K[0, 0], (v[ok] - K[1, 2]) * z / K[1, 1], z])
    zb = (T_base_optical[:3, :3] @ p + T_base_optical[:3, 3:4])[2]
    zb = zb[(zb > TABLE_Z_BAND[0]) & (zb < TABLE_Z_BAND[1])]
    if zb.size < MIN_TABLE_FRACTION * n_valid:
        return None, f"table not seen ({zb.size} of {n_valid} depth points in the table band)"
    hist, edges = np.histogram(zb, bins=np.arange(TABLE_Z_BAND[0], TABLE_Z_BAND[1] + BIN_M, BIN_M))
    k = int(np.argmax(hist))
    centre = 0.5 * (edges[k] + edges[k + 1])
    near = zb[np.abs(zb - centre) <= BIN_M]
    if near.size < MIN_TABLE_FRACTION * n_valid:
        return None, f"table not seen (no dominant horizontal surface: {near.size} of {n_valid})"
    return SHOULDER_Z_BASE - float(np.median(near)), ""
