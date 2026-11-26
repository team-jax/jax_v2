"""RealSense D435-like RGB-D camera rendered by MuJoCo.

Colour 848x480 (16:9 mode, ~69 x 43 deg), fx = fy = 615, principal point at the centre, no
distortion. Depth aligned to colour, uint16 millimetres (z-depth), 0 outside 0.2..3.0 m.
The pose comes from the robot model (jax_description, frame camera_color_optical_frame), the same
place vision_node reads it from (TF). Optical frame: x right, y down, z forward (OpenCV);
a MuJoCo camera looks along -z with y up, so cam = optical * Rx(pi).
"""
import math

import mujoco
import numpy as np

from jax_sim.world import BASE_POS, BASE_QUAT

WIDTH, HEIGHT = 848, 480
FX, FY, CX, CY = 615.0, 615.0, 424.0, 240.0
DEPTH_MIN_M, DEPTH_MAX_M = 0.2, 3.0
CAMERA_NAME = "rgbd"
OPTICAL_FRAME = "camera_color_optical_frame"


def _rpy(r, p, y):
    cr, sr, cp, sp, cy, sy = math.cos(r), math.sin(r), math.cos(p), math.sin(p), math.cos(y), math.sin(y)
    return np.array([[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
                     [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
                     [-sp, cp * sr, cp * cr]])


def _quat_to_mat(q):
    m = np.zeros(9)
    mujoco.mju_quat2Mat(m, np.asarray(q, float))
    return m.reshape(3, 3)


def optical_pose_world(xacro_path: str, frame: str = OPTICAL_FRAME):
    """(position (3,), rotation (3,3) whose columns are the optical x, y, z axes) in the world."""
    import xacro
    from urdf_parser_py.urdf import URDF
    robot = URDF.from_xml_string(xacro.process_file(xacro_path).toxml())
    T = np.eye(4)
    for name in robot.get_chain("base_link", frame, links=False):
        o = robot.joint_map[name].origin
        step = np.eye(4)
        step[:3, :3] = _rpy(*(o.rpy if o is not None and o.rpy else (0, 0, 0)))
        step[:3, 3] = o.xyz if o is not None and o.xyz else (0, 0, 0)
        T = T @ step
    Rb = _quat_to_mat(BASE_QUAT)
    return Rb @ T[:3, 3] + np.array(BASE_POS), Rb @ T[:3, :3]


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

    def capture(self):
        """Copy the world state into both scenes (fast; call while holding the world lock)."""
        d = self._world.data
        self._rgb.update_scene(d, camera=CAMERA_NAME)
        self._depth.update_scene(d, camera=CAMERA_NAME)

    def draw(self):
        """Render the captured scenes (slow; needs no lock)."""
        rgb = self._rgb.render().copy()
        z = self._depth.render()
        mm = np.where((z >= DEPTH_MIN_M) & (z <= DEPTH_MAX_M), np.round(z * 1000.0), 0).astype(np.uint16)
        return rgb, mm

    def render(self):
        self.capture()
        return self.draw()

    def project(self, p_world):
        p = self.R.T @ (np.asarray(p_world, float) - self.pos)
        return FX * p[0] / p[2] + CX, FY * p[1] / p[2] + CY, float(p[2])
