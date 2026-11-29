"""What camera_check measures per frame and how it judges it (docs/SETUP.md §11). No ROS here.

Nothing here needs the camera mount: the marker is judged in the camera frame and against the table plane in the
depth image. TF only enters the comparison with the measured tilt and the /vision/cube information row.
Status: PASS, WARN (passes, look at it), FAIL, N/A (could not be measured here: never a pass), INFO (not judged).
The exit code is 0 only when every required row is PASS or WARN.
"""
import math
import re
from collections import Counter
from dataclasses import dataclass, field

import cv2
import numpy as np

from jax_vision import tilt
from jax_vision.detect import (INNER_SHRINK, MIN_DEPTH_FRACTION, SIDE_TOL, TABLE_TOP_Z, MarkerSpec, _intersect,
                               _params, find_marker)

PASS, WARN, FAIL, NA, INFO = "PASS", "WARN", "FAIL", "N/A", "INFO"
OPTICAL_FRAME = "camera_color_optical_frame"
COLOR_ENCODINGS = ("rgb8", "bgr8", "mono8")     # vision_node.image_to_gray
DEPTH_ENCODINGS = ("16UC1", "mono16")           # vision_node.depth_to_mm
MIN_HZ = 25.0
MIN_DEPTH_SHARE = 0.5       # pixels of the aligned depth image with a value
MIN_MARKER_RATE = 0.9       # of the pairs
SMALL_MARKER_PX = 20.0      # side; below it decoding gets unreliable (a 4x4 marker is 6 cells wide)
GRAZING_DEG = 65.0          # marker face normal <-> view ray; beyond it a 40 mm marker loses its white border
SIDE_WARN = 0.1             # measured side vs marker_size_m; detect.SIDE_TOL (0.2) is where vision_node gives up
HEIGHT_TOL_M = 0.010        # marker over the table plane vs the expected height
MIN_CONFIRMED = 3           # frames whose plane has the marker on it, before the plane counts as the table
TILT_WARN_DEG = 2.0
TILT_SPREAD_WARN_DEG = 0.5
HFOV_DEG = (40.0, 110.0)    # plausible colour field of view (D415 69 deg)
CENTRE_OFF = 0.1            # principal point: within this fraction of the image size of the centre
# Where to look when the wanted marker is not seen: the common dictionaries (each *_1000 holds the smaller ones).
SCAN_DICTIONARIES = ("DICT_4X4_50", "DICT_4X4_1000", "DICT_5X5_1000", "DICT_6X6_1000", "DICT_7X7_1000",
                     "DICT_ARUCO_ORIGINAL", "DICT_APRILTAG_16h5", "DICT_APRILTAG_25h9", "DICT_APRILTAG_36h10",
                     "DICT_APRILTAG_36h11")
SCAN_FRAMES = 10


@dataclass
class Item:
    name: str
    status: str
    detail: str
    required: bool = True


@dataclass
class Stream:
    topic: str
    n: int = 0
    frames: Counter = field(default_factory=Counter)
    encodings: Counter = field(default_factory=Counter)
    sizes: Counter = field(default_factory=Counter)         # (width, height)
    times: list = field(default_factory=list)               # arrival (monotonic s)

    def add(self, frame_id, size, encoding=None, t=None):
        self.n += 1
        if t is not None:
            self.times.append(t)
        self.frames[frame_id] += 1
        self.sizes[size] += 1
        if encoding is not None:
            self.encodings[encoding] += 1

    def gaps_ms(self):
        """(95th percentile, largest) time between arrivals (ms), or None with fewer than two messages."""
        if len(self.times) < 2:
            return None
        g = np.diff(self.times) * 1000.0
        return float(np.percentile(g, 95)), float(g.max())


@dataclass
class Marker:
    reason: str                                  # "" = found
    corners: np.ndarray | None = None
    side_px: float = 0.0
    depth_fraction: float = 0.0
    centre_m: np.ndarray | None = None           # optical frame
    side_m: float | None = None                  # from depth; None: too little depth for it
    view_deg: float | None = None                # marker face normal <-> view ray (0 = square on), from the same depth


@dataclass
class Tilt:
    pitch_deg: float
    roll_deg: float
    up: np.ndarray                               # optical axes
    height_m: float                              # camera over the plane
    share: float
    rms_m: float
    marker_over_m: float | None                  # None: marker not seen, the plane is not confirmed as the table


@dataclass
class Collected:
    """One camera_check run."""
    duration: float
    simulator: bool = False
    color: Stream = field(default_factory=lambda: Stream("color"))
    depth: Stream = field(default_factory=lambda: Stream("aligned depth"))
    info: Stream = field(default_factory=lambda: Stream("camera_info"))
    n_pairs: int = 0
    n_same_size: int = 0
    n_examined: int = 0                          # pairs the marker was looked for in (the rest: too busy)
    K: np.ndarray | None = None
    D: tuple = ()
    distortion_model: str = ""
    depth_shares: list = field(default_factory=list)
    depth_medians: list = field(default_factory=list)       # m, of the pixels with a value
    depth_ranges: list = field(default_factory=list)        # (5th, 95th percentile) m, of the same
    markers: list = field(default_factory=list)
    errors: Counter = field(default_factory=Counter)         # frames that could not be read, by reason
    scan: Counter = field(default_factory=Counter)           # (dictionary, id) -> frames it was seen in
    n_scanned: int = 0
    tilts: list = field(default_factory=list)
    tilt_reasons: Counter = field(default_factory=Counter)   # why a frame gave no table plane
    device: dict | None = None                   # realsense2_camera's device_info
    device_why: str = ""
    profiles: dict = field(default_factory=dict)              # driver parameters: opened color / depth profile
    cube_n: int = 0
    cube_valid: int = 0
    cube_reasons: Counter = field(default_factory=Counter)    # of this tool, with vision_node's functions and TF
    cube_said: list = field(default_factory=list)             # vision_node's own log lines (/rosout) meanwhile
    node_marker: str = ""                        # what vision_node looks for, "DICT_4X4_50 id 0" ("" = it did not say)
    T_base_opt: np.ndarray | None = None
    T_base_screw: np.ndarray | None = None
    screw_parent: str = ""


@dataclass
class Config:
    spec: MarkerSpec = MarkerSpec()
    min_hz: float = MIN_HZ
    marker_height_m: float | None = None         # over the table; None = the cube's top (2 x top_to_center_m)
    color_profile: str = "848,480,30"            # what the launch was asked for
    depth_profile: str = "848,480,30"

    @property
    def height_m(self):
        return 2 * self.spec.top_to_center_m if self.marker_height_m is None else self.marker_height_m


# ---------------------------------------------------------------------------------------------- per frame
def _quad_mask(shape, corners, centre, shrink):
    mask = np.zeros(shape[:2], np.uint8)
    cv2.fillConvexPoly(mask, np.round(centre + shrink * (corners - centre)).astype(np.int32), 1)
    return mask > 0


def _rays(uv, K):
    uv = np.atleast_2d(np.asarray(uv, float))
    return np.stack([(uv[:, 0] - K[0, 2]) / K[0, 0], (uv[:, 1] - K[1, 2]) / K[1, 1], np.ones(len(uv))], axis=1)


def _face_from_depth(corners, centre, depth_mm, K):
    """(mean side (m), view angle (deg)): the corner rays cut the plane fitted to the depth on the marker, and that
    plane's normal against the ray to its centre. (None, None): too little depth."""
    v, u = np.nonzero(_quad_mask(depth_mm.shape, corners, centre, 0.9) & (depth_mm > 0))
    if len(u) < 30:
        return None, None
    p = _rays(np.stack([u, v], axis=1), K) * (depth_mm[v, u].astype(float) / 1000.0)[:, None]
    for _ in range(2):                                   # fit, drop the outliers, fit again
        c = p.mean(axis=0)
        n = np.linalg.eigh(np.cov((p - c).T))[1][:, 0]
        r = np.abs((p - c) @ n)
        keep = r <= max(3 * float(np.sqrt(np.mean(r ** 2))), 1e-4)
        if keep.sum() < 30:
            break
        p = p[keep]
    rays = _rays(corners, K)
    den = rays @ n
    if np.any(np.abs(den) < 1e-6):
        return None, None
    P = rays * (float(c @ n) / den)[:, None]
    view = tilt.angle_deg(_rays(centre, K)[0], n)
    return float(np.mean([np.linalg.norm(P[(i + 1) % 4] - P[i]) for i in range(4)])), min(view, 180.0 - view)


def measure_marker(gray, depth_mm, K, spec: MarkerSpec) -> Marker:
    """The wanted marker in this pair, in the camera frame only (detect.find_marker; no TF, no height or reach gate)."""
    corners, why = find_marker(gray, spec)
    if corners is None:
        return Marker(why)
    side_px = float(np.mean([np.linalg.norm(corners[(i + 1) % 4] - corners[i]) for i in range(4)]))
    centre = _intersect(*corners)
    if centre is None:
        return Marker("degenerate marker corners", corners, side_px)
    vals = depth_mm[_quad_mask(depth_mm.shape, corners, centre, INNER_SHRINK)]
    good = vals[vals > 0]
    m = Marker("", corners, side_px, depth_fraction=good.size / vals.size if vals.size else 0.0)
    if good.size:
        m.centre_m = _rays(centre, K)[0] * (float(np.median(good)) / 1000.0)
        m.side_m, m.view_deg = _face_from_depth(corners, centre, depth_mm, K)
    return m


def measure_tilt(depth_mm, K, marker_m):
    """(Tilt, "") or (None, reason) of one depth image."""
    plane, why = tilt.table_plane(depth_mm, K, marker_m)
    if plane is None:
        return None, why
    pitch, roll = tilt.pitch_roll(plane.normal)
    return Tilt(pitch, roll, plane.normal, plane.height_m, plane.share, plane.rms_m,
                None if marker_m is None else plane.over(marker_m)), ""


def scan_dictionaries(gray) -> set:
    """{(dictionary, id)} of every marker the common dictionaries decode in this image (false decodes included).
    4x4 ids below 50 are the same markers in DICT_4X4_50 and DICT_4X4_1000: only named as the first."""
    out = set()
    for name in SCAN_DICTIONARIES:
        d = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, name))
        _, ids, _ = cv2.aruco.detectMarkers(gray, d, parameters=_params())
        out |= {(name, int(i)) for i in ([] if ids is None else ids.ravel())
                if not (name == "DICT_4X4_1000" and i < 50)}
    return out


# ---------------------------------------------------------------------------------------------- judgement
def profile(text):
    """(width, height, fps) of "848,480,30" or the driver's "848x480x30"; None when it is neither."""
    m = re.fullmatch(r"\s*(\d+)\s*[,xX]\s*(\d+)\s*[,xX]\s*(\d+)\s*", text or "")
    return tuple(int(v) for v in m.groups()) if m else None


def _num(values, scale=1.0):
    a = np.asarray(values, float) * scale
    return f"{np.median(a):.1f} (min {a.min():.1f}, max {a.max():.1f})"


def _counts(counter, top=4):
    return ", ".join(f"{'x'.join(map(str, k)) if isinstance(k, tuple) else k} ({n})"
                     for k, n in counter.most_common(top))


def _device_items(c: Collected):
    if c.device is None:
        why = "simulator: no device" if c.simulator else c.device_why or "no answer from the RealSense driver"
        return [Item("device", NA, why), Item("usb", NA, why), Item("imu", NA, why, required=False)]
    d = c.device
    usb = d.get("usb_type", "")
    has_imu = "motion" in d.get("sensors", "").lower()
    items = [Item("device", PASS, f"{d.get('name', '?')}, serial {d.get('serial', '?')}, "
                                  f"firmware {d.get('firmware', '?')}, sensors {d.get('sensors', '?')}")]
    if not usb:
        items.append(Item("usb", NA, "the driver does not say"))
    elif usb.startswith("2"):
        items.append(Item("usb", WARN, f"USB {usb}: 848x480x30 is not offered on USB 2 (use a USB 3 port and cable, "
                                       "or color_profile/depth_profile:=640,480,30)"))
    else:
        items.append(Item("usb", PASS, f"USB {usb}"))
    items.append(Item("imu", INFO, "the device has an IMU (Motion Module); camera_check does not read it" if has_imu
                      else "no IMU on this device", required=False))
    return items


def _profile_item(c: Collected, cfg: Config):
    """What the driver opened against what the launch was asked for: it falls back to its default without failing."""
    if c.device is None:
        return Item("profile", NA, "simulator: no driver" if c.simulator else "no answer from the RealSense driver")
    opened = {"color": profile(c.profiles.get("color")), "depth": profile(c.profiles.get("depth"))}
    text, status = [], PASS
    for key, asked in (("color", cfg.color_profile), ("depth", cfg.depth_profile)):
        o = opened[key]
        got = "not reported" if o is None else "x".join(map(str, o))
        if o is None or o != profile(asked):
            status = WARN
            text.append(f"{key}: asked {asked}, opened {got}")
        else:
            text.append(f"{key} {got}")
    if opened["color"] and c.color.sizes and c.color.sizes.most_common(1)[0][0] != opened["color"][:2]:
        status = WARN
        text.append(f"images are {_counts(c.color.sizes)}")
    hint = "" if status == PASS else " (asked: camera_check --color-profile / --depth-profile)"
    return Item("profile", status, "; ".join(text) + hint)


def _stream_item(name, s: Stream, c: Collected, cfg: Config, encodings=()):
    hz = s.n / c.duration
    if s.n == 0:
        return Item(name, FAIL, f"no messages on {s.topic}")
    bad = []
    if hz < cfg.min_hz:
        bad.append(f"below {cfg.min_hz:g} Hz")
    if set(s.frames) != {OPTICAL_FRAME}:
        bad.append(f"frame_id {_counts(s.frames)}, expected {OPTICAL_FRAME}")
    if encodings and not set(s.encodings) <= set(encodings):
        bad.append(f"encoding {_counts(s.encodings)}: vision_node reads {', '.join(encodings)}")
    if len(s.sizes) > 1:
        bad.append("size changes")
    (w, h), _ = s.sizes.most_common(1)[0]
    enc = "/".join(s.encodings)
    text = f"{hz:.1f} Hz, {w}x{h}{' ' + enc if enc else ''}"
    if s.gaps_ms():
        text += ", gaps p95 {:.0f} max {:.0f} ms".format(*s.gaps_ms())
    return Item(name, FAIL if bad else PASS, text + ("; " + "; ".join(bad) if bad else ""))


def _pairs_items(c: Collected, cfg: Config):
    hz = c.n_pairs / c.duration
    items = [Item("pairs", PASS if hz >= cfg.min_hz else FAIL,
                  f"{hz:.1f} Hz of colour + aligned depth within 20 ms ({c.n_pairs} pairs)"
                  + ("" if hz >= cfg.min_hz else f"; below {cfg.min_hz:g} Hz"))]
    if c.n_pairs == 0:
        items.append(Item("sizes", NA, "no pairs"))
    else:
        same = c.n_same_size == c.n_pairs
        items.append(Item("sizes", PASS if same else FAIL, f"colour {_counts(c.color.sizes)}, aligned depth "
                          f"{_counts(c.depth.sizes)}" + ("" if same else ": depth is not aligned to colour")))
    return items


def _intrinsics_item(c: Collected):
    if c.K is None:
        return Item("intrinsics", NA, "no camera_info")
    fx, fy, cx, cy = c.K[0, 0], c.K[1, 1], c.K[0, 2], c.K[1, 2]
    (w, h), _ = c.info.sizes.most_common(1)[0]
    bad = []
    if not (fx > 0 and fy > 0):
        bad.append("focal length not positive")
    else:
        fov = math.degrees(2 * math.atan(w / (2 * fx)))
        if not HFOV_DEG[0] <= fov <= HFOV_DEG[1]:
            bad.append(f"field of view {fov:.0f} deg outside {HFOV_DEG[0]:.0f}-{HFOV_DEG[1]:.0f}")
        if abs(fx / fy - 1) > 0.05:
            bad.append("fx and fy differ by more than 5 %")
    if abs(cx - w / 2) > CENTRE_OFF * w or abs(cy - h / 2) > CENTRE_OFF * h:
        bad.append("principal point far from the image centre")
    if c.color.sizes and c.color.sizes.most_common(1)[0][0] != (w, h):
        bad.append(f"camera_info {w}x{h} but images {_counts(c.color.sizes)}")
    worst = max((abs(v) for v in c.D), default=0.0)
    dist = "no distortion" if worst < 1e-6 else \
        f"distortion {c.distortion_model} {[round(v, 4) for v in c.D]} (vision_node ignores it)"
    return Item("intrinsics", FAIL if bad else WARN if worst >= 1e-6 else PASS,
                f"fx {fx:.2f} fy {fy:.2f} cx {cx:.2f} cy {cy:.2f}, {dist}" + ("; " + "; ".join(bad) if bad else ""))


def _depth_item(c: Collected):
    if not c.depth_shares:
        return Item("depth", NA, "no depth image read")
    share = float(np.median(c.depth_shares))
    return Item("depth", PASS if share >= MIN_DEPTH_SHARE else FAIL,
                f"{100 * share:.0f} % of the pixels have a value, median {np.median(c.depth_medians):.2f} m, "
                "5-95 %: {:.2f}-{:.2f} m".format(*np.median(c.depth_ranges, axis=0))
                + ("" if share >= MIN_DEPTH_SHARE else f"; below {100 * MIN_DEPTH_SHARE:.0f} %"))


def _scan_text(c: Collected, cfg: Config):
    if not c.n_scanned:
        return ""
    same = [(i, n) for (d, i), n in c.scan.most_common() if d == cfg.spec.dictionary and n > c.n_scanned / 2]
    if same:
        i, n = same[0]
        return (f"; configured ID {cfg.spec.marker_id} not seen, ID {i} of {cfg.spec.dictionary} seen instead in {n}/"
                f"{c.n_scanned} scanned frames (that marker: launch marker_id:={i}, camera_check --marker-id {i})")
    if not c.scan:
        return f"; no marker of {len(SCAN_DICTIONARIES)} dictionaries in {c.n_scanned} frames"
    return f"; seen in {c.n_scanned} scanned frames: " + ", ".join(
        f"{d} id {i} x{n}" + (" (few frames: likely a false decode)" if n <= c.n_scanned / 2 else "")
        for (d, i), n in c.scan.most_common(6))


def _marker_items(c: Collected, cfg: Config):
    names = ("marker", "marker depth", "marker side", "marker height")
    if not c.n_examined:
        return [Item(n, NA, "no pair examined") for n in names]
    found = [m for m in c.markers if m.reason == ""]
    rate = len(found) / c.n_examined
    ok = rate >= MIN_MARKER_RATE
    want = f"{cfg.spec.dictionary} id {cfg.spec.marker_id}"
    text = f"{want} in {len(found)}/{c.n_examined} pairs"
    if not ok:
        text += " (" + _counts(Counter(m.reason for m in c.markers if m.reason)) + ")"
    if not found:
        return [Item("marker", FAIL, text + _scan_text(c, cfg))] + [Item(n, NA, "marker not seen") for n in names[1:]]
    px = float(np.median([m.side_px for m in found]))
    text += f", side {_num([m.side_px for m in found])} px"
    small = px < SMALL_MARKER_PX
    views = [m.view_deg for m in found if m.view_deg is not None]
    grazing = bool(views) and float(np.median(views)) > GRAZING_DEG
    if views:
        text += f", seen {np.median(views):.0f} deg off its face normal"
    items = [Item("marker", FAIL if not ok else WARN if small or grazing else PASS,
                  text + ("; small" if small else "") + ("; grazing view" if grazing else ""))]

    frac = float(np.median([m.depth_fraction for m in found]))
    located = [m for m in found if m.centre_m is not None]
    where = "" if not located else ", centre (camera frame) " + " ".join(
        f"{v:+.3f}" for v in np.median([m.centre_m for m in located], axis=0)) + " m"
    items.append(Item("marker depth", PASS if frac >= MIN_DEPTH_FRACTION else FAIL,
                      f"{100 * frac:.0f} % of the marker has depth{where}"))

    sides = [m.side_m for m in found if m.side_m is not None]
    size = cfg.spec.size_m
    if not sides:
        items.append(Item("marker side", NA, "too little depth on the marker"))
    else:
        off = float(np.median(sides)) / size - 1
        status = PASS if abs(off) <= SIDE_WARN else WARN if abs(off) <= SIDE_TOL else FAIL
        items.append(Item("marker side", status, f"{_num(sides, 1000)} mm from depth, marker_size_m "
                          f"{1000 * size:.1f} mm ({100 * off:+.1f} %)"
                          + ("" if status == PASS else ": printed in another size?")))
    over = [t.marker_over_m for t in c.tilts if t.marker_over_m is not None]
    if not over:
        items.append(Item("marker height", NA, "no table plane under the marker"
                          + (f": {c.tilt_reasons.most_common(1)[0][0]}" if c.tilt_reasons else "")))
    else:
        err = float(np.median(over)) - cfg.height_m
        good = abs(err) <= HEIGHT_TOL_M
        items.append(Item("marker height", PASS if good else FAIL,
                          f"{_num(over, 1000)} mm over the table plane, expected {1000 * cfg.height_m:.0f} mm"
                          + ("" if good else " (marker not on the cube's top? --marker-height)")))
    return items


def summarize_tilt(c: Collected, cfg: Config):
    """Median tilt: {pitch_deg, roll_deg, up, spread_deg, view_deg, height_m, share, rms_m, n, why} or None (no plane at all).
    why "" = the plane is the table: the marker is the expected height over it (a marker stuck flat on a wall is not)."""
    on_it = [t for t in c.tilts if t.marker_over_m is not None]
    use = on_it or c.tilts
    if not use:
        return None
    if len(on_it) < max(MIN_CONFIRMED, len(c.tilts) / 2):
        why = "no marker on it; a wall looks the same"
    else:
        over = float(np.median([t.marker_over_m for t in on_it]))
        why = "" if abs(over - cfg.height_m) <= HEIGHT_TOL_M else \
            f"the marker is {1000 * over:.0f} mm over it, expected {1000 * cfg.height_m:.0f} mm"
    up = np.median([t.up for t in use], axis=0)
    up /= np.linalg.norm(up)
    pitch, roll = tilt.pitch_roll(up)
    spread = max(float(np.std([t.pitch_deg for t in use])), float(np.std([t.roll_deg for t in use])))
    return {"pitch_deg": pitch, "roll_deg": roll, "up": up, "spread_deg": spread,
            "view_deg": tilt.angle_deg(up, (0.0, 0.0, -1.0)),
            "height_m": float(np.median([t.height_m for t in use])), "share": float(np.median([t.share for t in use])),
            "rms_m": float(np.median([t.rms_m for t in use])), "n": len(use), "why": why}


def _tilt_items(c: Collected, cfg: Config):
    items = []
    if c.simulator or c.device is None:
        imu = "not available (no device)"
    else:
        imu = "not available: no IMU on this device" if "motion" not in c.device.get("sensors", "").lower() else \
            "not available: the device has one, camera_check does not read it"
    s = summarize_tilt(c, cfg)
    if s is None:
        why = c.tilt_reasons.most_common(1)[0][0] if c.tilt_reasons else "no depth image read"
        items.append(Item("tilt (depth)", NA, f"no table plane: {why}"))
    else:
        text = (f"pitch {s['pitch_deg']:.2f} roll {s['roll_deg']:.2f} deg, spread {s['spread_deg']:.2f} deg over "
                f"{s['n']} frames; camera {s['height_m']:.3f} m over the plane ({100 * s['share']:.0f} % of the "
                f"points, {1000 * s['rms_m']:.1f} mm rms), optical axis {s['view_deg']:.0f} deg off its normal"
                + (" (grazing)" if s["view_deg"] > GRAZING_DEG else ""))
        if s["why"]:
            items.append(Item("tilt (depth)", NA, f"a plane, not confirmed as the table ({s['why']}): {text}"))
        else:
            wide = s["spread_deg"] > TILT_SPREAD_WARN_DEG
            items.append(Item("tilt (depth)", WARN if wide else PASS, text + "; assumes a level table"))
    items.append(Item("tilt (imu)", NA, imu, required=False))
    measured = s is not None and not s["why"]
    used = "depth plane (level table assumed)" if measured else "none"
    items.append(Item("tilt source", INFO, used, required=False))
    if c.T_base_opt is None:
        items.append(Item("tilt vs TF", NA, f"no TF base_link <- {OPTICAL_FRAME}", required=False))
    else:
        up = tilt.up_of(c.T_base_opt[:3, :3])
        p, r = tilt.pitch_roll(up)
        over = c.T_base_opt[2, 3] - TABLE_TOP_Z
        text = f"TF pitch {p:.2f} roll {r:.2f} deg, camera {over:.3f} m over the model's table"
        if not measured:
            items.append(Item("tilt vs TF", NA, text + "; nothing measured to compare", required=False))
        else:
            off = tilt.angle_deg(up, s["up"])
            items.append(Item("tilt vs TF", WARN if off > TILT_WARN_DEG else PASS,
                              f"{text}; measured - TF: pitch {s['pitch_deg'] - p:+.2f} roll {s['roll_deg'] - r:+.2f} "
                              f"deg ({off:.2f} deg together)", required=False))
    return items


def _cube_item(c: Collected, cfg: Config):
    """What the node itself made of it. vision_node logs why it rejects a marker it found (throttled to one line per
    5 s) and says nothing about "marker not seen", so valid=false alone does not tell the two apart."""
    if c.cube_n == 0:
        return Item("/vision/cube", INFO, "no messages (vision_node not running?)", required=False)
    text = f"{c.cube_n / c.duration:.1f} Hz, valid {c.cube_valid}/{c.cube_n}"
    if c.node_marker:
        text += f", vision_node looks for {c.node_marker}"
        if c.node_marker != f"{cfg.spec.dictionary} id {cfg.spec.marker_id}":
            text += " (NOT what this tool looks for)"
    if c.cube_said:
        text += f"; vision_node's log ({len(c.cube_said)} lines, last): {c.cube_said[-1]}"
    elif c.cube_valid == 0:
        text += "; vision_node logged no rejected marker: it saw none"
    if c.cube_valid < c.cube_n and c.cube_reasons:
        text += f"; this tool with the same detector and TF: {_counts(c.cube_reasons, 3)}"
    return Item("/vision/cube", INFO, text, required=False)


def evaluate(c: Collected, cfg: Config) -> list:
    items = _device_items(c) + [_profile_item(c, cfg),
                                _stream_item("colour", c.color, c, cfg, COLOR_ENCODINGS),
                                _stream_item("aligned depth", c.depth, c, cfg, DEPTH_ENCODINGS),
                                _stream_item("camera_info", c.info, c, cfg)]
    items += _pairs_items(c, cfg) + [_intrinsics_item(c), _depth_item(c)]
    if c.errors:
        items.append(Item("frames", FAIL, f"unreadable: {_counts(c.errors)}"))
    items += _marker_items(c, cfg) + _tilt_items(c, cfg) + [_cube_item(c, cfg)]
    return items


def correction(c: Collected, cfg: Config):
    """(JAX_XACRO_ARGS value, note) for the measured tilt, or (None, why there is none)."""
    s = summarize_tilt(c, cfg)
    if s is None or s["why"]:
        return None, "no tilt measured on a table the marker confirms"
    if s["spread_deg"] > TILT_SPREAD_WARN_DEG:
        return None, f"the camera moved while measuring (spread {s['spread_deg']:.2f} deg): fix it and measure again"
    if c.T_base_opt is None or c.T_base_screw is None:
        return None, "no TF to keep the position and yaw of"
    R_screw_opt = c.T_base_screw[:3, :3].T @ c.T_base_opt[:3, :3]
    note = ""
    if c.screw_parent not in ("", "base_link", "camera_holder_tilt"):
        note = f"the camera now hangs off {c.screw_parent}: this line fixes it to base_link"
    return tilt.mount_args(c.T_base_screw, R_screw_opt, s["up"]), note


def exit_code(items) -> int:
    return 0 if all(i.status in (PASS, WARN) for i in items if i.required) else 1


def table(items) -> str:
    w = max(len(i.name) for i in items)
    return "\n".join(f"{i.status:4}  {i.name:{w}}  {i.detail}" + ("" if i.required or i.status == INFO
                                                                   else "  [not required]") for i in items)
