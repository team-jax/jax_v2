"""vision_node: /vision/cube (jax_interfaces/CubeState) per colour + aligned depth pair (docs/ARCHITECTURE.md §5.3).

Inputs: /camera/camera/color/image_raw (rgb8, bgr8, mono8), /camera/camera/aligned_depth_to_color/image_raw
(16UC1 mm, 0 = no value), /camera/camera/color/camera_info (K only), TF base_link <- colour frame.
One message per pair, stamped with the colour image; valid=false (zeros) when the cube is not found, never
a stale value (filling gaps is robot_service's job, TODO #9).
"""
import json
import math
import os
import threading

import message_filters
import numpy as np
import rclpy
from ament_index_python.packages import get_package_share_directory
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
from rclpy.time import Time
from sensor_msgs.msg import CameraInfo, Image
from std_msgs.msg import String
from tf2_ros import Buffer, TransformListener

from jax_interfaces.msg import CubeState
from jax_interfaces.srv import HandOffset
from jax_vision.detect import CubeDetection, MarkerSpec, detect_cube, invalid
from jax_vision.hand_offset import HandModel, depth_points, hand_offset, table_distance

COLOR_TOPIC = "/camera/camera/color/image_raw"
DEPTH_TOPIC = "/camera/camera/aligned_depth_to_color/image_raw"
INFO_TOPIC = "/camera/camera/color/camera_info"
BASE_FRAME = "base_link"
SYNC_QUEUE, SYNC_SLOP_S = 10, 0.02
INFO_S = 1.0


def _rows(msg: Image, bytes_per_px: int) -> np.ndarray:
    """(height, width * bytes_per_px) uint8 view of the pixel bytes, honouring the row step."""
    row = msg.width * bytes_per_px
    if msg.step < row or len(msg.data) < msg.step * msg.height:
        raise ValueError(f"image too short: {msg.width}x{msg.height} step {msg.step}, {len(msg.data)} bytes")
    buf = np.frombuffer(bytes(msg.data), np.uint8)[:msg.step * msg.height]
    return buf.reshape(msg.height, msg.step)[:, :row]


def image_to_gray(msg: Image) -> np.ndarray:
    """rgb8, bgr8 or mono8 Image -> (h, w) uint8 grey."""
    if msg.encoding == "mono8":
        return np.ascontiguousarray(_rows(msg, 1))
    if msg.encoding in ("rgb8", "bgr8"):
        px = _rows(msg, 3).reshape(msg.height, msg.width, 3).astype(np.float32)
        w = (0.299, 0.587, 0.114) if msg.encoding == "rgb8" else (0.114, 0.587, 0.299)
        g = px[:, :, 0] * w[0] + px[:, :, 1] * w[1] + px[:, :, 2] * w[2]
        return np.clip(np.round(g), 0, 255).astype(np.uint8)
    raise ValueError(f"unsupported colour encoding '{msg.encoding}' (rgb8, bgr8, mono8)")


def depth_to_mm(msg: Image) -> np.ndarray:
    """16UC1 / mono16 Image (mm) -> (h, w) uint16."""
    if msg.encoding not in ("16UC1", "mono16"):
        raise ValueError(f"unsupported depth encoding '{msg.encoding}' (16UC1, mono16)")
    dt = np.dtype(">u2" if msg.is_bigendian else "<u2")
    return np.ascontiguousarray(_rows(msg, 2)).view(dt).reshape(msg.height, msg.width).astype(np.uint16)


def transform_to_matrix(t) -> np.ndarray:
    """geometry_msgs TransformStamped -> (4, 4) homogeneous matrix (parent <- child)."""
    q, p = t.transform.rotation, t.transform.translation
    x, y, z, w = q.x, q.y, q.z, q.w
    T = np.eye(4)
    T[:3, :3] = [[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                 [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                 [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]]
    T[:3, 3] = (p.x, p.y, p.z)
    return T


class VisionNode(Node):
    def __init__(self):
        super().__init__("vision_node")
        p = self.declare_parameter
        self.spec = MarkerSpec(dictionary=str(p("marker_dictionary", MarkerSpec.dictionary).value),
                               marker_id=int(p("marker_id", MarkerSpec.marker_id).value),
                               size_m=float(p("marker_size_m", MarkerSpec.size_m).value),
                               top_to_center_m=float(p("marker_to_center_m", MarkerSpec.top_to_center_m).value))
        self.K = None
        self._warned_distortion = False
        self.pub = self.create_publisher(CubeState, "/vision/cube",
                                         QoSProfile(depth=10, reliability=ReliabilityPolicy.RELIABLE))
        self.create_subscription(CameraInfo, INFO_TOPIC, self._on_info, qos_profile_sensor_data)
        color = message_filters.Subscriber(self, Image, COLOR_TOPIC, qos_profile=qos_profile_sensor_data)
        depth = message_filters.Subscriber(self, Image, DEPTH_TOPIC, qos_profile=qos_profile_sensor_data)
        self.sync = message_filters.ApproximateTimeSynchronizer([color, depth], queue_size=SYNC_QUEUE,
                                                                slop=SYNC_SLOP_S)
        self.sync.registerCallback(self._on_pair)
        self.depth = self.hand = None            # /vision/hand_offset: the newest depth image; the model (loaded at first use)
        self.cube_xy = None
        self.frames, self.frames_t = 0, None
        self.info_pub = self.create_publisher(String, "/vision/info", 10)
        self.create_timer(INFO_S, self._info)
        self.create_service(HandOffset, "/vision/hand_offset", self._on_hand_offset)
        threading.Thread(target=self._load_hand, daemon=True).start()
        self.tf = Buffer()
        self.tf_listener = TransformListener(self.tf, self)
        self.get_logger().info(f"vision_node: marker {self.spec.dictionary} id {self.spec.marker_id}, "
                               f"{1000 * self.spec.size_m:.1f} mm -> /vision/cube")

    def _on_info(self, msg):
        self.K = np.array(msg.k, dtype=np.float64).reshape(3, 3)
        if not self._warned_distortion and any(abs(v) > 1e-6 for v in msg.d):
            self._warned_distortion = True
            self.get_logger().warn(f"camera_info has lens distortion {list(msg.d)}: vision_node ignores it "
                                   "(K only); corners will be off near the image edges")

    def _info(self):
        """What the page shows under the camera picture (/vision/info, JSON)."""
        now = self.get_clock().now().nanoseconds * 1e-9
        fps = 0.0 if self.frames_t is None else self.frames / max(now - self.frames_t, 1e-3)
        self.frames, self.frames_t = 0, now
        out = {"fps": round(fps, 1), "marker": self.spec.marker_id}
        try:
            d, T = self.depth, None
            if d is not None and fps > 0 and self.K is not None:
                T = transform_to_matrix(self.tf.lookup_transform(BASE_FRAME, d.header.frame_id, Time()))
                t = table_distance(depth_points(depth_to_mm(d), self.K, T))
                out.update(w=d.width, h=d.height, pitch_deg=round(math.degrees(math.asin(-T[2, 2])), 1),
                           table_cm=None if t is None else round(100 * t, 1),
                           height_cm=None if t is None else round(100 * (T[2, 3] - (1.2125 - t)), 1))
        except Exception as e:
            self.get_logger().warn(f"info: {e}", throttle_duration_sec=30.0)
        self.info_pub.publish(String(data=json.dumps(out)))

    def _load_hand(self):
        try:
            share = os.path.join(get_package_share_directory("jax_description"), "robot_v3")
            self.hand = HandModel(os.path.join(share, "urdf", "JAXV3_Assembly.urdf"),
                                  os.path.join(share, "meshes", "JAXV3_Assembly"))
        except Exception as e:                    # the cube is still found without it
            self.get_logger().warn(f"hand model not loaded, no /vision/hand_offset: {e!r}")

    def _on_hand_offset(self, req, res):
        try:
            if self.hand is None or self.depth is None or self.K is None:
                raise ValueError("no hand model" if self.hand is None else "no depth image")
            T = transform_to_matrix(self.tf.lookup_transform(BASE_FRAME, self.depth.header.frame_id, Time()))
            t, res.message = hand_offset(depth_points(depth_to_mm(self.depth), self.K, T), self.hand.at(req.q14),
                                         req.table_z, self.cube_xy)
            res.success = t is not None
            if t is not None:
                res.offset.x, res.offset.y, res.offset.z = (float(v) for v in t)
        except Exception as e:
            res.success, res.message = False, f"hand offset: {e}"
        self.get_logger().info(f"hand offset: {res.message}")
        return res

    def _detect(self, color, depth) -> CubeDetection:
        if self.K is None:
            return invalid("no camera_info")
        if (depth.width, depth.height) != (color.width, color.height):
            return invalid(f"depth not aligned to color (depth {depth.width}x{depth.height}, "
                           f"color {color.width}x{color.height})")
        frame = color.header.frame_id
        try:
            T = transform_to_matrix(self.tf.lookup_transform(BASE_FRAME, frame, Time()))
        except Exception as e:
            return invalid(f"no TF {BASE_FRAME} <- {frame}: {e}")
        return detect_cube(image_to_gray(color), depth_to_mm(depth), self.K, T, self.spec)

    def _on_pair(self, color, depth):
        self.depth = depth
        self.frames += 1
        try:
            det = self._detect(color, depth)
        except Exception as e:                    # never let one bad frame kill the node
            det = invalid(f"internal error: {e!r}")
            self.get_logger().error(det.reason)
        if not det.valid and det.reason != "marker not seen" and not det.reason.startswith("internal error"):
            self.get_logger().warn(f"cube not valid: {det.reason}", throttle_duration_sec=5.0)
        m = CubeState()
        m.header.stamp, m.header.frame_id = color.header.stamp, BASE_FRAME
        if det.valid:
            m.position.x, m.position.y, m.position.z = (float(v) for v in det.position)
            m.yaw_deg = float(det.yaw_deg)
            m.confidence = float(det.confidence)
            self.cube_xy = (m.position.x, m.position.y)
        m.valid = bool(det.valid)
        self.pub.publish(m)


def main(args=None):
    rclpy.init(args=args)
    node = VisionNode()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()
