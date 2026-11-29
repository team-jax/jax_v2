"""RealSense D415-like RGB-D camera rendered by MuJoCo (the D455 until 2026-11-28).

Colour 848x480 (16:9 mode), fx = fy from the D415 colour field of view (COLOR_HFOV_DEG; Intel D400 datasheet),
principal point at the centre, no distortion. On the robot the real values come from camera_info.
Depth aligned to colour, uint16 millimetres (z-depth), 0 = no value:
- nearer than Min-Z (D415: about 0.45 m at 1280x720; Min-Z scales with the depth resolution, x 848/1280);
- farther than 3 m;
- outside the depth field of view (DEPTH_HFOV_DEG x DEPTH_VFOV_DEG, narrower than the colour one), taken about
  the colour optical axis: a band of about 31 px at the left and right image edges and 15 px at the top and
  bottom. (The real band also shifts with distance, since the depth origin is 15 mm from the colour lens, and the
  stereo match leaves a band of its own; neither is modelled.)
The pose comes from the robot model (jax_description, frame camera_color_optical_frame), the same
place vision_node reads it from (TF). Optical frame: x right, y down, z forward (OpenCV);
a MuJoCo camera looks along -z with y up, so cam = optical * Rx(pi).
"""
import math

import mujoco
import numpy as np

from jax_common import urdf_links, xacro_args
from jax_sim.world import BASE_POS, BASE_QUAT

# Intel RealSense D415. Numbers: RealSense "D401, D415, D430, D457 GMSL" comparison table (2026-04; the D400 series
# datasheet itself could not be fetched here), case and lens offsets from realsense2_description _d415.urdf.xacro.
# See docs/ARCHITECTURE.md §5.3.
CAMERA_MODEL = "D415"
WIDTH, HEIGHT = 848, 480
COLOR_HFOV_DEG = 69.0                   # RGB sensor FOV H x V 69 x 42 deg, rolling shutter, 1920x1080
CX, CY = 424.0, 240.0
FX = FY = round(CX / math.tan(math.radians(COLOR_HFOV_DEG / 2)), 1)     # 617.0 px; VFOV then 42.5 deg
DEPTH_HFOV_DEG, DEPTH_VFOV_DEG = 65.0, 40.0                             # depth FOV H x V (+-3 deg), up to 1280x720
DEPTH_MIN_M = round(0.45 * 848 / 1280, 3)                               # Min-Z ~45 cm (at 1280x720) -> 0.298 m
DEPTH_MAX_M = 3.0                                                       # D415 ideal range 0.5-3 m
# case (realsense2_description sensor_d415 collision box: width x height x depth) and its centre seen from the colour
# lens in the colour optical frame (x right, y down, z forward): the colour lens sits 35 mm left of the case centre
CASE_SIZE_M = (0.099, 0.023, 0.02005)
CASE_CENTRE_FROM_LENS = (0.035, 0.0, 0.0)
CAMERA_NAME = "rgbd"
OPTICAL_FRAME = "camera_color_optical_frame"
# jax.urdf.xacro camera mount arguments: env JAX_XACRO_ARGS (the stack's one setting, jax_common.xacro_args);
# sim_node parameters of the same names go on top (mount_args)
XACRO_ARGS = xacro_args.ARGS


def _rpy(r, p, y):
    cr, sr, cp, sp, cy, sy = math.cos(r), math.sin(r), math.cos(p), math.sin(p), math.cos(y), math.sin(y)
    return np.array([[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
                     [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
                     [-sp, cp * sr, cp * cr]])


def _quat_to_mat(q):
    m = np.zeros(9)
    mujoco.mju_quat2Mat(m, np.asarray(q, float))
    return m.reshape(3, 3)


def depth_fov_mask(width: int = WIDTH, height: int = HEIGHT) -> np.ndarray:
    """(height, width) bool: pixels inside the depth field of view (about the colour optical axis)."""
    tu, tv = math.tan(math.radians(DEPTH_HFOV_DEG / 2)), math.tan(math.radians(DEPTH_VFOV_DEG / 2))
    u = (np.arange(width) - CX) / FX
    v = (np.arange(height) - CY) / FY
    return (np.abs(v)[:, None] <= tv) & (np.abs(u)[None, :] <= tu)


def xacro_mappings(args: dict | None) -> dict:
    """xacro argument strings; a list / tuple value (e.g. camera_xyz from a launch file) becomes "x y z"."""
    out = {}
    for k, v in (args or {}).items():
        out[k] = " ".join(repr(float(x)) for x in v) if isinstance(v, (list, tuple)) else str(v)
    return out


def mount_args(params: dict | None = None, environ=None) -> tuple[dict, list]:
    """(xacro arguments sim_node renders with, names whose parameter overrides a different env value).

    Base: env JAX_XACRO_ARGS, the camera mount robot_state_publisher and web_node use too (jax_common.xacro_args;
    ValueError when malformed). On top: the sim_node parameters (XACRO_ARGS) that are set ("" / None = unset)."""
    out = xacro_args.from_env(environ)
    given = xacro_mappings({k: v for k, v in (params or {}).items() if v not in ("", None)})
    differ = sorted(k for k, v in given.items() if out.get(k) != v)
    out.update(given)
    return out, differ


def model_frames(xacro_path: str, mappings: dict | None = None, frames=(OPTICAL_FRAME, "Holder")) -> dict:
    """{frame: 4x4 base_link <- frame} from the model's joint origins (xacro with these arguments).

    The simulator's camera (and Holder) is placed once, fixed in the world. A frame that hangs off a moving joint
    (e.g. camera_parent = an arm link) would be wrong as soon as that joint moves, so that is refused here rather
    than silently taken at the zero pose. vision_node reads the camera pose from TF, which would follow such a
    parent on the real robot."""
    import xacro
    from urdf_parser_py.urdf import URDF
    text = xacro.process_file(xacro_path, mappings=xacro_mappings(mappings)).toxml()
    urdf_links.check(text)
    robot = URDF.from_xml_string(text)
    out = {}
    for frame in frames:
        T = np.eye(4)
        for name in robot.get_chain("base_link", frame, links=False):
            j = robot.joint_map[name]
            if j.type != "fixed":
                raise ValueError(f"{frame} hangs off the moving joint {name} ({j.type}): the simulator places it "
                                 "fixed in the world; a moving camera parent is not supported in the simulator yet")
            o = j.origin
            step = np.eye(4)
            step[:3, :3] = _rpy(*(o.rpy if o is not None and o.rpy else (0, 0, 0)))
            step[:3, 3] = o.xyz if o is not None and o.xyz else (0, 0, 0)
            T = T @ step
        out[frame] = T
    return out


def _base_rot():
    """world <- base_link rotation as MuJoCo has it: the compiler normalizes body quaternions, and BASE_QUAT
    (0.7071068, ...) is 6e-8 off unit length. Unnormalized, the camera sat ~1e-7 m / rad off the model's pose relative
    to the rendered base (found by test_base_pose_reads_back_the_model_frame)."""
    q = np.asarray(BASE_QUAT, float)
    return _quat_to_mat(q / np.linalg.norm(q))


def world_pose(T_base):
    """base_link 4x4 -> (position (3,), rotation (3,3)) in the world."""
    Rb = _base_rot()
    return Rb @ T_base[:3, 3] + np.array(BASE_POS), Rb @ T_base[:3, :3]


def optical_pose_world(xacro_path: str, frame: str = OPTICAL_FRAME, mappings: dict | None = None):
    """(position (3,), rotation (3,3) whose columns are the optical x, y, z axes) in the world.
    mappings: xacro arguments, e.g. {"camera_pitch_deg": "55"} (XACRO_ARGS)."""
    return world_pose(model_frames(xacro_path, mappings, frames=(frame,))[frame])


class SimCamera:
    def __init__(self, world, pos, R):
        self._world = world
        self.pos = np.asarray(pos, float)
        self.R = np.asarray(R, float)
        m = world.model
        cam = m.camera(CAMERA_NAME).id
        r_mj = self.R @ np.diag([1.0, -1.0, -1.0])
        q = np.zeros(4)
        mujoco.mju_mat2Quat(q, r_mj.flatten())
        m.cam_pos[cam] = self.pos
        m.cam_quat[cam] = q
        m.cam_fovy[cam] = math.degrees(2 * math.atan(CY / FY))
        m.vis.global_.offwidth = max(m.vis.global_.offwidth, WIDTH)
        m.vis.global_.offheight = max(m.vis.global_.offheight, HEIGHT)
        mujoco.mj_forward(m, world.data)          # data.cam_xpos/xmat now use the new pose
        self._rgb = mujoco.Renderer(m, HEIGHT, WIDTH)
        self._depth = mujoco.Renderer(m, HEIGHT, WIDTH)
        self._depth.enable_depth_rendering()
        self._fov = depth_fov_mask()

    def base_pose(self):
        """(position (3,), rotation (3,3)) of the rendered camera as base_link <- camera_color_optical_frame: read
        back from the MuJoCo camera (world body), so it is what the renderer uses."""
        m = self._world.model
        cam = m.camera(CAMERA_NAME).id
        R_opt = _quat_to_mat(m.cam_quat[cam]) @ np.diag([1.0, -1.0, -1.0])
        Rb = _base_rot()
        return Rb.T @ (np.asarray(m.cam_pos[cam], float) - np.array(BASE_POS)), Rb.T @ R_opt

    def capture(self):
        """Copy the world state into both scenes (fast; call while holding the world lock)."""
        d = self._world.data
        self._rgb.update_scene(d, camera=CAMERA_NAME)
        self._depth.update_scene(d, camera=CAMERA_NAME)

    def draw(self):
        """Render the captured scenes (slow; needs no lock)."""
        rgb = self._rgb.render().copy()
        z = self._depth.render()
        mm = np.where((z >= DEPTH_MIN_M) & (z <= DEPTH_MAX_M) & self._fov, np.round(z * 1000.0), 0).astype(np.uint16)
        return rgb, mm

    def render(self):
        self.capture()
        return self.draw()

    def project(self, p_world):
        p = self.R.T @ (np.asarray(p_world, float) - self.pos)
        return FX * p[0] / p[2] + CX, FY * p[1] / p[2] + CY, float(p[2])
