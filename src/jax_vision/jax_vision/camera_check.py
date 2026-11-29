"""camera_check: do the RealSense streams arrive, is the marker seen, how is the camera tilted? (docs/SETUP.md §11)

    ros2 run jax_vision camera_check [--out DIR] [--png] [--color-profile 640,480,30 --depth-profile 640,480,30]

Read-only: it subscribes, asks the driver for its device info and parameters, prints a table, and writes DIR/
camera_check.json (--png: one annotated frame; --npz: that frame's raw colour, depth and K). Nothing is published, no parameter is set, nothing touches CAN. Run it beside
`ros2 launch jax_bringup camera.launch.py`. The judgement is jax_vision.check (no camera mount needed), the tilt
jax_vision.tilt. Exit code: 0 every required row passes, 1 not, 2 bad arguments.
Against the simulator (a /sim/status publisher) the device rows read N/A, so the exit code is 1 there.
"""
import argparse
import json
import math
import os
import queue
import subprocess
import sys
import threading
import time
from collections import Counter

import cv2
import message_filters
import numpy as np
import rclpy
import yaml
from rclpy.executors import ExternalShutdownException, SingleThreadedExecutor
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
from rclpy.time import Time
from rcl_interfaces.msg import Log
from rcl_interfaces.srv import GetParameters
from sensor_msgs.msg import CameraInfo, Image
from tf2_ros import Buffer, TransformListener

from jax_interfaces.msg import CubeState
from jax_vision import check
from jax_vision.detect import MarkerSpec, invalid, locate_cube
from jax_vision.vision_node import (BASE_FRAME, COLOR_TOPIC, DEPTH_TOPIC, INFO_TOPIC, SYNC_QUEUE, SYNC_SLOP_S, _rows,
                                    depth_to_mm, image_to_gray, transform_to_matrix)

DRIVER = "/camera/camera"                       # realsense2_camera node (jax_bringup.camera)
PROFILE_PARAMS = {"color": "rgb_camera.color_profile", "depth": "depth_module.depth_profile"}
SCREW_FRAME = "camera_bottom_screw_frame"       # origin of the URDF's sensor_d415 macro
TILT_EVERY_S = 0.5
ANSWER_S = 5.0


def image_to_bgr(msg) -> np.ndarray:
    """Colour image for the annotated PNG."""
    if msg.encoding == "mono8":
        return cv2.cvtColor(image_to_gray(msg), cv2.COLOR_GRAY2BGR)
    px = np.ascontiguousarray(_rows(msg, 3)).reshape(msg.height, msg.width, 3)
    return cv2.cvtColor(px, cv2.COLOR_RGB2BGR) if msg.encoding == "rgb8" else px.copy()


class CameraCheck(Node):
    def __init__(self, cfg: check.Config, duration: float):
        super().__init__("camera_check")
        self.cfg, self.c = cfg, check.Collected(duration)
        self.lock = threading.Lock()
        self.counting = False
        self.first_pair = threading.Event()
        self.jobs = queue.Queue(maxsize=2)          # pairs for the worker; full = it is busy, the pair is only counted
        self.last_tilt = -math.inf
        self.unseen, self.unseen_t = [], -math.inf  # grey frames without the marker (dictionary scan)
        self.shot = None                            # (colour, depth message, Marker): a frame with the marker wins
        for s, topic in ((self.c.color, COLOR_TOPIC), (self.c.depth, DEPTH_TOPIC), (self.c.info, INFO_TOPIC)):
            s.topic = topic
        sub = self.create_subscription
        sub(CameraInfo, INFO_TOPIC, self._on_info, qos_profile_sensor_data)
        sub(CubeState, "/vision/cube", self._on_cube, QoSProfile(depth=10, reliability=ReliabilityPolicy.RELIABLE))
        sub(Log, "/rosout", self._on_log, QoSProfile(depth=100, reliability=ReliabilityPolicy.RELIABLE))
        color = message_filters.Subscriber(self, Image, COLOR_TOPIC, qos_profile=qos_profile_sensor_data)
        depth = message_filters.Subscriber(self, Image, DEPTH_TOPIC, qos_profile=qos_profile_sensor_data)
        color.registerCallback(lambda m: self._count(self.c.color, m))
        depth.registerCallback(lambda m: self._count(self.c.depth, m))
        self.sync = message_filters.ApproximateTimeSynchronizer([color, depth], queue_size=SYNC_QUEUE,
                                                                slop=SYNC_SLOP_S)
        self.sync.registerCallback(self._on_pair)
        self.tf = Buffer()
        self.tf_listener = TransformListener(self.tf, self)
        from importlib.util import find_spec
        self.info_client = None
        if find_spec("realsense2_camera_msgs"):
            from realsense2_camera_msgs.srv import DeviceInfo
            self.info_client = self.create_client(DeviceInfo, f"{DRIVER}/device_info")
            self.info_type = DeviceInfo
        self.param_client = self.create_client(GetParameters, f"{DRIVER}/get_parameters")
        self.vision_client = self.create_client(GetParameters, "/vision_node/get_parameters")

    # ---------------------------------------------------------------- subscriptions (executor thread)
    def _count(self, stream, m):
        if self.counting:
            with self.lock:
                stream.add(m.header.frame_id, (m.width, m.height), m.encoding, time.monotonic())

    def _on_info(self, m):
        K = np.array(m.k, dtype=np.float64).reshape(3, 3)
        with self.lock:
            self.c.K, self.c.D, self.c.distortion_model = K, tuple(m.d), m.distortion_model
            if self.counting:
                self.c.info.add(m.header.frame_id, (m.width, m.height), t=time.monotonic())

    def _on_cube(self, m):
        if self.counting:
            with self.lock:
                self.c.cube_n += 1
                self.c.cube_valid += bool(m.valid)

    def _on_log(self, m):
        if self.counting and m.name == "vision_node":
            with self.lock:
                self.c.cube_said.append(m.msg)

    def _on_pair(self, color, depth):
        self.first_pair.set()
        if not self.counting:
            return
        with self.lock:
            self.c.n_pairs += 1
            self.c.n_same_size += (color.width, color.height) == (depth.width, depth.height)
        try:
            self.jobs.put_nowait((color, depth))
        except queue.Full:
            pass

    # ---------------------------------------------------------------- per pair (worker thread)
    def work(self):
        while True:
            job = self.jobs.get()
            if job is None:
                return
            try:
                self._examine(*job)
            except Exception as e:                  # one bad frame is a row in the table, not the end
                with self.lock:
                    self.c.errors[str(e) or repr(e)] += 1

    def _examine(self, color, depth):
        K, now = self.c.K, time.monotonic()
        gray, mm = image_to_gray(color), depth_to_mm(depth)
        valid = mm > 0
        near, median, far = (np.percentile(mm[valid], (5, 50, 95)) / 1000.0) if valid.any() else (math.nan,) * 3
        with self.lock:
            self.c.depth_shares.append(float(valid.mean()))
            self.c.depth_medians.append(float(median))
            self.c.depth_ranges.append((float(near), float(far)))
        if K is None or gray.shape != mm.shape:
            return
        m = check.measure_marker(gray, mm, K, self.cfg.spec)
        t, why = None, None
        if now - self.last_tilt >= TILT_EVERY_S:
            self.last_tilt = now
            t, why = check.measure_tilt(mm, K, m.centre_m)
        cube_why = self._cube_reason(m, mm, K)
        with self.lock:
            self.c.n_examined += 1
            self.c.markers.append(m)
            if t is not None:
                self.c.tilts.append(t)
            elif why is not None:
                self.c.tilt_reasons[why] += 1
            if cube_why:
                self.c.cube_reasons[cube_why] += 1
        if m.reason and now - self.unseen_t >= TILT_EVERY_S and len(self.unseen) < check.SCAN_FRAMES:
            self.unseen_t = now
            self.unseen.append(gray)
        if self.shot is None or not m.reason or self.shot[2].reason:
            self.shot = (color, depth, m)

    def _cube_reason(self, m, mm, K) -> str:
        """Why vision_node's detector rejects this pair ("" = it does not): the same functions, the same TF."""
        if m.reason:
            return m.reason
        if self.c.T_base_opt is None:
            return f"no TF {BASE_FRAME} <- {check.OPTICAL_FRAME}"
        try:
            det = locate_cube(m.corners, mm, K, self.c.T_base_opt, self.cfg.spec)
        except Exception as e:
            det = invalid(f"internal error: {e!r}")
        return "" if det.valid else det.reason.split(":")[0]

    # ---------------------------------------------------------------- one-off questions (main thread)
    def _ask(self, client, request, timeout=ANSWER_S):
        if client is None or not client.wait_for_service(timeout_sec=timeout):
            return None
        f = client.call_async(request)
        end = time.monotonic() + timeout
        while not f.done() and time.monotonic() < end:
            time.sleep(0.02)
        return f.result() if f.done() else None

    def ask_driver(self):
        c = self.c
        if c.simulator:
            return
        r = self._ask(self.info_client, self.info_type.Request()) if self.info_client is not None else None
        if r is None:
            c.device_why = ("realsense2_camera_msgs is not installed" if self.info_client is None else
                            f"no answer from {DRIVER}/device_info: {rs_enumerate()}")
            return
        c.device = {"name": r.device_name, "serial": r.serial_number, "firmware": r.firmware_version,
                    "usb_type": r.usb_type_descriptor, "sensors": r.sensors, "physical_port": r.physical_port}
        p = self._ask(self.param_client, GetParameters.Request(names=list(PROFILE_PARAMS.values())))
        if p is not None:
            c.profiles = {k: v.string_value for k, v in zip(PROFILE_PARAMS, p.values)}

    def ask_vision_node(self):
        p = self._ask(self.vision_client, GetParameters.Request(names=["marker_dictionary", "marker_id"]), 2.0)
        if p is not None:
            self.c.node_marker = f"{p.values[0].string_value} id {p.values[1].integer_value}"

    def look_up_tf(self):
        def get(frame):
            try:
                return transform_to_matrix(self.tf.lookup_transform(BASE_FRAME, frame, Time()))
            except Exception:
                return None
        self.c.T_base_opt, self.c.T_base_screw = get(check.OPTICAL_FRAME), get(SCREW_FRAME)
        try:
            frames = yaml.safe_load(self.tf.all_frames_as_yaml()) or {}
            self.c.screw_parent = str((frames.get(SCREW_FRAME) or {}).get("parent", ""))
        except yaml.YAMLError:
            pass

    def scan(self):
        found = sum(m.reason == "" for m in self.c.markers)
        if not self.c.n_examined or found / self.c.n_examined >= check.MIN_MARKER_RATE:
            return
        for gray in self.unseen:
            self.c.n_scanned += 1
            self.c.scan.update(check.scan_dictionaries(gray))


def rs_enumerate() -> str:
    """What librealsense itself sees, for the case that the driver does not answer."""
    try:
        r = subprocess.run(["rs-enumerate-devices", "-s"], capture_output=True, text=True, timeout=15)
    except (OSError, subprocess.SubprocessError) as e:
        return f"rs-enumerate-devices: {e}"
    lines = [line.strip() for line in (r.stdout or r.stderr).splitlines() if line.strip()]
    return "rs-enumerate-devices: " + (" / ".join(lines[-3:]) or f"exit {r.returncode}")


def annotate(msg, m: check.Marker, items) -> np.ndarray:
    img = image_to_bgr(msg)
    if m.corners is not None:
        cv2.polylines(img, [np.round(m.corners).astype(np.int32)], True, (0, 255, 0), 2)
        cv2.circle(img, tuple(int(round(v)) for v in m.corners[0]), 4, (0, 0, 255), -1)
    for i, item in enumerate([x for x in items if x.name.startswith(("colour", "aligned", "marker", "tilt ("))]):
        color = {check.PASS: (0, 220, 0), check.FAIL: (0, 0, 255)}.get(item.status, (0, 200, 255))
        y, text = 18 + 17 * i, f"{item.status} {item.name}: {item.detail}"[:int(img.shape[1] / 7.2)]
        cv2.putText(img, text, (6, y), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(img, text, (6, y), cv2.FONT_HERSHEY_SIMPLEX, 0.42, color, 1, cv2.LINE_AA)
    return img


def report(c: check.Collected, cfg: check.Config, items, line, note) -> dict:
    def stream(s):
        gaps = s.gaps_ms()
        return {"topic": s.topic, "n": s.n, "hz": s.n / c.duration, "frame_id": dict(s.frames),
                "gap_p95_ms": gaps and gaps[0], "gap_max_ms": gaps and gaps[1],
                "encoding": dict(s.encodings), "size": {f"{w}x{h}": n for (w, h), n in s.sizes.items()}}

    def stats(values, scale=1.0):
        a = np.asarray([v for v in values if v is not None and math.isfinite(v)], float) * scale
        return None if a.size == 0 else {"n": int(a.size), "median": float(np.median(a)), "min": float(a.min()),
                                         "max": float(a.max()), "std": float(a.std())}
    found = [m for m in c.markers if m.reason == ""]
    located = [m.centre_m for m in found if m.centre_m is not None]
    s = check.summarize_tilt(c, cfg)
    return {
        "source": "simulator" if c.simulator else "no camera (the driver did not answer)" if c.device is None
        else f"camera {c.device.get('name')} serial {c.device.get('serial')}",
        "time": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "duration_s": c.duration, "exit_code": check.exit_code(items),
        "items": [vars(i) for i in items],
        "device": c.device, "opened_profiles": c.profiles,
        "asked_profiles": {"color": cfg.color_profile, "depth": cfg.depth_profile},
        "streams": {"color": stream(c.color), "aligned_depth": stream(c.depth), "camera_info": stream(c.info)},
        "pairs": {"n": c.n_pairs, "hz": c.n_pairs / c.duration, "same_size": c.n_same_size, "examined": c.n_examined},
        "K": None if c.K is None else c.K.tolist(), "D": list(c.D), "distortion_model": c.distortion_model,
        "depth_valid_share": stats(c.depth_shares), "depth_median_m": stats(c.depth_medians),
        "depth_p5_m": stats([r[0] for r in c.depth_ranges]), "depth_p95_m": stats([r[1] for r in c.depth_ranges]),
        "marker": {"dictionary": cfg.spec.dictionary, "id": cfg.spec.marker_id, "size_m": cfg.spec.size_m,
                   "found": len(found), "reasons": dict(Counter(m.reason for m in c.markers if m.reason)),
                   "side_px": stats([m.side_px for m in found]),
                   "side_mm": stats([m.side_m for m in found], 1000.0),
                   "view_deg": stats([m.view_deg for m in found]),
                   "depth_fraction": stats([m.depth_fraction for m in found]),
                   "centre_camera_m": None if not located else np.median(located, axis=0).tolist(),
                   "over_plane_mm": stats([t.marker_over_m for t in c.tilts], 1000.0),
                   "other_dictionaries": {f"{d} id {i}": n for (d, i), n in c.scan.items()},
                   "scanned_frames": c.n_scanned},
        "tilt": None if s is None else dict(s, up=s["up"].tolist(), source="depth plane, level table assumed"),
        "tilt_no_plane": dict(c.tilt_reasons),
        "T_base_optical": None if c.T_base_opt is None else c.T_base_opt.tolist(),
        "jax_xacro_args": line, "jax_xacro_args_note": note,
        "vision_cube": {"node_marker": c.node_marker, "n": c.cube_n, "valid": c.cube_valid, "reasons": dict(c.cube_reasons),
                        "vision_node_log": c.cube_said},
        "frame_errors": dict(c.errors),
    }


def parse_args(argv):
    p = argparse.ArgumentParser(prog="camera_check", description=__doc__.splitlines()[0])
    p.add_argument("--duration", type=float, default=10.0, help="measuring time (s)")
    p.add_argument("--wait", type=float, default=10.0, help="how long to wait for the first pair (s)")
    p.add_argument("--out", default="/tmp/jax_camera_check", help="folder for camera_check.json / .png")
    p.add_argument("--png", action="store_true", help="also save one annotated colour frame")
    p.add_argument("--npz", action="store_true", help="also save one raw frame (colour, depth, K), lossless")
    p.add_argument("--min-hz", type=float, default=check.MIN_HZ, help="required rate of the streams and pairs")
    p.add_argument("--color-profile", default="848,480,30", help="the color_profile the launch was given")
    p.add_argument("--depth-profile", default="848,480,30", help="the depth_profile the launch was given")
    p.add_argument("--marker-dictionary", default=MarkerSpec.dictionary)
    p.add_argument("--marker-id", type=int, default=MarkerSpec.marker_id)
    p.add_argument("--marker-size", type=float, default=MarkerSpec.size_m, help="black square side (m)")
    p.add_argument("--marker-height", type=float, default=None,
                   help="marker over the table (m); default the cube's top, 0 for a sheet of paper on the table")
    a = p.parse_args(argv)
    if not (math.isfinite(a.duration) and a.duration > 0):
        p.error("--duration must be positive")
    if not hasattr(cv2.aruco, a.marker_dictionary):
        p.error(f"unknown dictionary {a.marker_dictionary}")
    for name in ("color_profile", "depth_profile"):
        if check.profile(getattr(a, name)) is None:
            p.error(f"--{name.replace('_', '-')} must be width,height,fps")
    return a


def main(args=None):
    from rclpy.utilities import remove_ros_args
    argv = sys.argv if args is None else [sys.argv[0], *args]
    a = parse_args(remove_ros_args(argv)[1:])
    # whole frames need the shared-memory profile, as vision_node (ARCHITECTURE §7.1); read when rclpy starts
    shm = os.environ.get("JAX_SHM_PROFILES_FILE")
    if shm:
        os.environ["FASTRTPS_DEFAULT_PROFILES_FILE"] = shm
    cfg = check.Config(MarkerSpec(a.marker_dictionary, a.marker_id, a.marker_size), a.min_hz, a.marker_height,
                       a.color_profile, a.depth_profile)
    rclpy.init(args=argv)
    node = CameraCheck(cfg, a.duration)
    ex = SingleThreadedExecutor()
    ex.add_node(node)

    def spin():
        try:
            ex.spin()
        except ExternalShutdownException:
            pass
    spinner, worker = threading.Thread(target=spin, daemon=True), threading.Thread(target=node.work, daemon=True)
    spinner.start()
    worker.start()
    c, code = node.c, 1
    try:
        print(f"camera_check: waiting for {COLOR_TOPIC} + aligned depth (up to {a.wait:g} s)", flush=True)
        node.first_pair.wait(a.wait)
        c.simulator = node.count_publishers("/sim/status") > 0
        node.ask_driver()
        node.ask_vision_node()
        node.look_up_tf()
        print(f"camera_check: measuring {a.duration:g} s", flush=True)
        node.counting = True
        time.sleep(a.duration)
        node.counting = False
        node.jobs.put(None)
        worker.join(10.0)
        node.scan()
        items = check.evaluate(c, cfg)
        line, note = check.correction(c, cfg)
        print("\nSIMULATOR run: nothing below is the real camera." if c.simulator else "")
        print(check.table(items))
        if line is not None:
            print("\nCamera mount with the measured tilt (current position and yaw kept; nothing was applied). Only for "
                  "a camera fixed\nwhere it was measured: the tilt of a hand-held camera is not a mount calibration.\n"
                  f'export JAX_XACRO_ARGS="{line}"' + (f"\nnote: {note}" if note else ""))
        else:
            print(f"\nno JAX_XACRO_ARGS line: {note}")
        code = check.exit_code(items)
        os.makedirs(a.out, exist_ok=True)
        path = os.path.join(a.out, "camera_check.json")
        with open(path, "w") as f:
            json.dump(report(c, cfg, items, line, note), f, indent=1, ensure_ascii=False)
        saved = path
        if a.png and node.shot is not None:
            png = os.path.join(a.out, "camera_check.png")
            cv2.imwrite(png, annotate(node.shot[0], node.shot[2], items))
            saved += f", {png}"
        if a.npz and node.shot is not None:
            npz = os.path.join(a.out, "camera_check.npz")
            np.savez_compressed(npz, color_bgr=image_to_bgr(node.shot[0]), depth=depth_to_mm(node.shot[1]), K=c.K)
            saved += f", {npz}"
        failed = [i.name for i in items if i.required and i.status not in (check.PASS, check.WARN)]
        print(f"\n{'PASS' if code == 0 else 'NOT PASSED: ' + ', '.join(failed)}\nsaved {saved}", flush=True)
    except KeyboardInterrupt:
        print("camera_check: interrupted")
    finally:
        ex.shutdown()
        spinner.join(2.0)
        node.destroy_node()
        rclpy.try_shutdown()
    return code


if __name__ == "__main__":
    sys.exit(main())
