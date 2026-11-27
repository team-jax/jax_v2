"""vision_node: /vision/cube (jax_interfaces/CubeState) per colour + aligned depth pair (docs/ARCHITECTURE.md §5.3).

Inputs: /camera/camera/color/image_raw (rgb8, bgr8, mono8), /camera/camera/aligned_depth_to_color/image_raw
(16UC1 mm, 0 = no value), /camera/camera/color/camera_info (K only), TF base_link <- colour frame.
One message per pair, stamped with the colour image; valid=false (zeros) when the cube is not found, never
a stale value (filling gaps is robot_service's job, TODO #9).
"""
import message_filters
import numpy as np
import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
from rclpy.time import Time
from sensor_msgs.msg import CameraInfo, Image
from tf2_ros import Buffer, TransformListener

from jax_interfaces.msg import CubeState
from jax_vision.detect import CubeDetection, MarkerSpec, detect_cube, invalid

COLOR_TOPIC = "/camera/camera/color/image_raw"
DEPTH_TOPIC = "/camera/camera/aligned_depth_to_color/image_raw"
INFO_TOPIC = "/camera/camera/color/camera_info"
BASE_FRAME = "base_link"
SYNC_QUEUE, SYNC_SLOP_S = 10, 0.02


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
