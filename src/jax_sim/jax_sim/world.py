"""MuJoCo world: robot_v3 (URDF_1109) + table + 50 mm cube with an ArUco marker on top.

Values follow MUJOCO_SIM2SIM.md section 0 / model README 4, 5.3, 6, 10 (see the plan's Global
Constraints). World frame = the model README's document frame (z up, floor at z = 0).

Servo emulation: position actuators (arm kp 500 kd 40, fingers kp 40 kd 2) with torque limits,
plus gravity compensation applied only to *powered* joints (qfrc_applied = gravity torque from
mj_rne with zero velocity), so a limp AK45 (no command / command timeout) falls under gravity.
Body gravcomp cannot do that per motor (spec deviation recorded in the design doc).

Friction is set per contact pair to Isaac's averaging rule (MuJoCo's default is the max):
finger-cube 2.0, cube-table 1.6, finger-table 1.6, other robot-cube 1.2, other robot-table 0.8.
Finger-cube pairs also resist twisting (condim 4, torsion 0.005 m; WorldParams.finger_cube_*); the others are
condim 3 (sliding only). Robot/cube/table contacts are explicit pairs only; the floor collides dynamically.
"""
import math
import os
import re
import tempfile
from dataclasses import dataclass

import mujoco
import numpy as np

from jax_common.joints import JointTable

TIMESTEP = 0.002
BASE_POS = (0.0, 0.01, -0.005)
BASE_QUAT = (0.7071068, 0.0, 0.0, -0.7071068)
TABLE_CENTER = (-0.625, 0.0, 0.715)
TABLE_HALF = (0.40, 0.60, 0.02)
TABLE_D_M = 0.4725               # shoulder axis -> table top that TABLE_CENTER means
CUBE_HALF = 0.025
CUBE_MASS = 0.040
CUBE_Z = 0.735 + CUBE_HALF

ARM_KP, ARM_KV = 500.0, 40.0
FINGER_KP, FINGER_KV, FINGER_ARMATURE = 40.0, 2.0, 2e-4
FORCE_LIMIT = {0: 8.0, 1: 8.0, 2: 8.0, 3: 8.0, 4: 3.92, 5: 1.96, 6: 0.92, 9: 0.177}  # by Isaac index
FINGER_FORCE_LIMIT = 0.177
FINGER_ISAAC = {7, 8, 10, 11, 12, 13}

# model README 6.1 order: first links finger 1, 2, thumb; then distal links finger 1, 2, thumb
PAD_BODIES = ("Finger_1_1", "Finger_2_1", "Finger_3_1", "Finger_1_2", "Finger_2_2", "Finger_3_2")
THUMB_PADS = (2, 5)          # force magnitude; the others: -f_x in the link frame, >= 0
PALM_BODIES = ("MG996R", "RotationBody")

MU = {"finger_cube": 2.0, "cube_table": 1.6, "finger_table": 1.6, "robot_cube": 1.2, "robot_table": 0.8}
# collision bits: robot geoms never collide with each other or (dynamically) with cube/table
BIT_FLOOR, BIT_ROBOT, BIT_CUBE = 1, 2, 4
# The camera holder's collision mesh (robot_v3 Holder_1_collision.stl) is the holder's bounding box: 10 x 11 x 26 cm
# around the bracket the camera sits on, so it encloses the lens or stands in front of it. It goes in a geom group
# that is not rendered by default (camera images, viewer); it still takes part in contacts. The real holder is
# behind the lens at every mount setting (scripts/camera_coverage.py checks this). The holder turns with the camera
# pitch like in jax_description (World.set_holder_pose).
HIDDEN_GROUP = 3
HIDDEN_BODIES = ("Holder",)


@dataclass
class WorldParams:
    cube_rgba: tuple = (0.5, 0.5, 0.5, 1.0)
    table_rgba: tuple = (0.15, 0.15, 0.15, 1.0)
    aruco: bool = True
    aruco_dict: str = "DICT_4X4_50"
    aruco_id: int = 0
    aruco_size_m: float = 0.040
    # A limp (unpowered) AK45 is a geared motor: back-driving it has friction and damping.
    # Without these the hanging arm drifts/swings forever (frictionless pendulum). Not in the spec;
    # chosen so a limp joint still falls under real gravity loads but stops on small ones.
    ak45_damping: float = 0.5           # N*m*s/rad
    table_d_m: float = TABLE_D_M        # shoulder axis -> table top (docs/SETUP.md: sim_node -p table_d_m:=0.4775)
    ak45_frictionloss: float = 0.15     # N*m
    # Reflected rotor inertia of the geared arm actuators (AK45 36:1, hobby servos). Isaac used 0; here
    # the light forearm-roll / hand-roll / RotationBody links otherwise limit-cycle at their torque limit
    # (one 2 ms step at 3.92 N*m on ~1e-4 kg*m^2 overshoots by tens of degrees). Not in the spec.
    arm_armature: float = 0.01          # kg*m^2
    # MuJoCo's soft contacts creep under a steady shear load: a cube pinched at mu 2.0 with 1-2 N slid down the
    # pads ~1 cm/s and the grasp policy dropped it (plan 4 Task 6). The noslip pass removes the creep, like
    # PhysX (training) and real rubber pads. With it the chain lifts 15.3-16.0 cm (README: 14.3-16.0). Not in the spec.
    noslip_iterations: int = 10
    # Finger pad x cube contacts are patches, not points: the real cube is wrapped in rubber and pressed on 12 mm FSR
    # pads. condim 3 (MuJoCo point contact) has no twisting friction at all (friction[2] is ignored), so an edge
    # pinch can walk off the cube. condim 4 adds torsional friction: max spin torque = torsion x normal force (m).
    # A uniform circular patch of radius R with Coulomb mu carries (2/3) mu R F_n; mu 2.0, R ~ 4 mm (inside the 6 mm
    # pad radius) -> 0.005 m. User decision 2026-11-27 (scripts/cell_map.py: shorter contact walk and pivot on the
    # weak cells, 34/45 vs 18/45 there; whole reach map 97.6 vs 97.1 %, with the 60-step push 98.6 %). Not in the spec.
    finger_cube_condim: int = 4
    finger_cube_torsion: float = 0.005  # m


def _aruco_png(params: WorldParams, path: str) -> None:
    """Marker centred on a white 50 mm face (marker side aruco_size_m), written as PNG."""
    import cv2
    px_per_m = 4000
    face = int(round(2 * CUBE_HALF * px_per_m))
    side = int(round(params.aruco_size_m * px_per_m))
    d = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, params.aruco_dict))
    draw = getattr(cv2.aruco, "generateImageMarker", None) or cv2.aruco.drawMarker   # OpenCV < 4.7
    marker = draw(d, params.aruco_id, side)
    img = np.full((face, face), 255, np.uint8)
    o = (face - side) // 2
    img[o:o + side, o:o + side] = marker
    cv2.imwrite(path, cv2.cvtColor(img, cv2.COLOR_GRAY2RGB))


def _yaw_quat(yaw: float) -> np.ndarray:
    return np.array([math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2)])


class World:
    def __init__(self, model, data, table, names, act_of, pad_geoms, cube_geoms, pad_bodies):
        self.model, self.data = model, data
        self.cube_z = CUBE_Z                             # a cube lying on the table
        self.joint_names = tuple(names)
        self._table = table
        self._act = act_of                       # joint name -> actuator id
        self._kp = {n: model.actuator_gainprm[a, 0] for n, a in act_of.items()}
        self._kv = {n: -model.actuator_biasprm[a, 2] for n, a in act_of.items()}
        self._powered = {n: True for n in names}
        self._dof = {n: model.jnt_dofadr[model.joint(n).id] for n in names}
        self._qadr = {n: model.jnt_qposadr[model.joint(n).id] for n in names}
        self._pad_geoms = pad_geoms              # geom id -> pad index
        self._cube_geoms = cube_geoms
        self._pad_bodies = pad_bodies            # pad index -> body id
        self._scratch = mujoco.MjData(model)
        self._grav = np.zeros(model.nv)
        cube_jnt = model.joint("cube_free").id
        self._cube_q = model.jnt_qposadr[cube_jnt]
        self._cube_v = model.jnt_dofadr[cube_jnt]
        self.set_targets({n: 0.0 for n in names})

    # ------------------------------------------------------------------ build
    @staticmethod
    def build(robot_dir: str, table: JointTable, params: WorldParams = WorldParams(),
              holder_pose=None, head=None) -> "World":
        """holder_pose: 4x4 base_link <- Holder from jax_description (jax_sim.camera.model_frames); None = robot_v3's.
        head: robot_v4's neck and head (jax_sim.head.parts), drawn only: no contacts, no mass. None = not drawn."""
        urdf_path = os.path.join(robot_dir, "urdf", "JAXV3_Assembly.urdf")
        meshdir = os.path.join(robot_dir, "meshes", "JAXV3_Assembly")
        text = open(urdf_path).read()
        text = re.sub(r"<visual>.*?</visual>", "", text, flags=re.S)      # .dae: MuJoCo cannot read
        text = text.replace("../meshes/JAXV3_Assembly/", "")
        text = re.sub(r"(<robot\b[^>]*>)", r'\1<mujoco><compiler meshdir="%s" discardvisual="false" '
                      r'fusestatic="false" balanceinertia="true"/></mujoco>' % meshdir, text, count=1)
        spec = mujoco.MjSpec.from_string(text)
        spec.option.timestep = TIMESTEP
        # PD with kv 40 on light links is unstable under the default (explicit) Euler integrator
        # (kv/I*dt ~ 8); implicitfast integrates actuator damping implicitly, like Isaac's PD drive.
        spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
        spec.option.noslip_iterations = params.noslip_iterations

        base = spec.body("base_link")
        base.pos, base.quat = BASE_POS, BASE_QUAT

        robot_geoms = []
        for b in spec.bodies:
            for i, g in enumerate(b.geoms):
                g.name = f"{b.name}_col{i}"
                g.contype, g.conaffinity = BIT_ROBOT, 0
                if b.name in HIDDEN_BODIES:
                    g.group = HIDDEN_GROUP
                robot_geoms.append((b.name, g.name))

        names = []
        for j in spec.joints:
            names.append(j.name)
            j.damping, j.frictionloss = [0.0, 0.0, 0.0], 0.0
        isaac = {jt.joint: jt.isaac for jt in table.joints}
        if set(names) != set(isaac):
            raise ValueError(f"URDF joints {sorted(names)} != joint table {sorted(isaac)}")
        for n in names:
            i = isaac[n]
            if i <= 3:                                   # AK45 joints (Isaac 0-3)
                spec.joint(n).damping = [params.ak45_damping, 0.0, 0.0]
                spec.joint(n).frictionloss = params.ak45_frictionloss
            finger = i in FINGER_ISAAC
            spec.joint(n).armature = FINGER_ARMATURE if finger else params.arm_armature
            a = spec.add_actuator(name=f"act_{n}", target=n, trntype=mujoco.mjtTrn.mjTRN_JOINT)
            a.set_to_position(kp=FINGER_KP if finger else ARM_KP, kv=FINGER_KV if finger else ARM_KV)
            lim = FINGER_FORCE_LIMIT if finger else FORCE_LIMIT[i]
            a.forcelimited = mujoco.mjtLimited.mjLIMITED_TRUE
            a.forcerange = [-lim, lim]
            a.ctrllimited = mujoco.mjtLimited.mjLIMITED_FALSE

        wb = spec.worldbody
        wb.add_geom(name="floor", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[3, 3, 0.1],
                    contype=BIT_FLOOR, conaffinity=BIT_ROBOT | BIT_CUBE, rgba=[0.35, 0.35, 0.38, 1])
        wb.add_light(pos=[0.0, 0.0, 3.0], dir=[0.0, 0.0, -1.0], diffuse=[0.8, 0.8, 0.8])
        wb.add_geom(name="table", type=mujoco.mjtGeom.mjGEOM_BOX, size=list(TABLE_HALF),
                    pos=[*TABLE_CENTER[:2], TABLE_CENTER[2] + TABLE_D_M - params.table_d_m],
                    rgba=list(params.table_rgba), contype=0, conaffinity=0)
        cube = wb.add_body(name="cube", pos=[-0.285, 0.26, CUBE_Z + TABLE_D_M - params.table_d_m])
        cube.add_freejoint(name="cube_free")
        cube.add_geom(name="cube_box", type=mujoco.mjtGeom.mjGEOM_BOX, size=[CUBE_HALF] * 3,
                      mass=CUBE_MASS, rgba=list(params.cube_rgba), contype=BIT_CUBE, conaffinity=0)
        cube_geoms = ["cube_box"]
        if params.aruco:
            png = os.path.join(tempfile.mkdtemp(prefix="jax_sim_"), "aruco.png")
            _aruco_png(params, png)
            spec.add_texture(name="aruco_tex", type=mujoco.mjtTexture.mjTEXTURE_2D, file=png)
            mat = spec.add_material(name="aruco_mat")
            mat.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = "aruco_tex"
            # thin visual plate on the top face (no collision, no mass)
            cube.add_geom(name="cube_marker", type=mujoco.mjtGeom.mjGEOM_BOX,
                          size=[CUBE_HALF, CUBE_HALF, 0.0002], pos=[0, 0, CUBE_HALF + 0.0002],
                          material="aruco_mat", contype=0, conaffinity=0, mass=0.0, density=0.0)
        wb.add_camera(name="rgbd", pos=[0, 0, 1.2], fovy=45.0)

        pad_names = set(PAD_BODIES)
        for body, g in robot_geoms:
            finger = body in pad_names
            mu_c = MU["finger_cube" if finger else "robot_cube"]
            spec.add_pair(name=f"{g}__cube", geomname1=g, geomname2="cube_box",
                          condim=params.finger_cube_condim if finger else 3,
                          friction=[mu_c, mu_c, params.finger_cube_torsion if finger else 0.005, 0.0001, 0.0001])
            mu_t = MU["finger_table" if finger else "robot_table"]
            spec.add_pair(name=f"{g}__table", geomname1=g, geomname2="table", condim=3,
                          friction=[mu_t, mu_t, 0.005, 0.0001, 0.0001])
        spec.add_pair(name="cube__table", geomname1="cube_box", geomname2="table", condim=3,
                      friction=[MU["cube_table"], MU["cube_table"], 0.005, 0.0001, 0.0001])

        for part in head or ():
            quat = np.zeros(4)
            mujoco.mju_mat2Quat(quat, np.ascontiguousarray(part.T[:3, :3], float).flatten())
            spec.add_mesh(name=f"head_{part.link}", uservert=part.verts.flatten(), userface=part.faces.flatten(),
                          inertia=mujoco.mjtMeshInertia.mjMESH_INERTIA_SHELL)
            base.add_geom(name=f"head_{part.link}", type=mujoco.mjtGeom.mjGEOM_MESH, meshname=f"head_{part.link}",
                          pos=list(part.T[:3, 3]), quat=list(quat), rgba=part.rgba, contype=0, conaffinity=0,
                          mass=0.0, density=0.0)

        model = spec.compile()
        data = mujoco.MjData(model)
        act_of = {n: model.actuator(f"act_{n}").id for n in names}
        pad_geoms = {}
        pad_bodies = {}
        for k, b in enumerate(PAD_BODIES):
            bid = model.body(b).id
            pad_bodies[k] = bid
            for gid in range(model.ngeom):
                if model.geom_bodyid[gid] == bid:
                    pad_geoms[gid] = k
        cube_ids = {model.geom(n).id for n in cube_geoms}
        w = World(model, data, table, names, act_of, pad_geoms, cube_ids, pad_bodies)
        w.cube_z = CUBE_Z + TABLE_D_M - params.table_d_m
        if holder_pose is not None:
            w.set_holder_pose(holder_pose)
        w.reset_robot()
        w.place_cube(-0.285, 0.26, 0.0)
        return w

    def set_holder_pose(self, T_base_holder) -> None:
        """Place the (static) Holder body: 4x4 base_link <- Holder, e.g. turned with the camera pitch."""
        b = self.model.body("Holder").id
        q = np.zeros(4)
        mujoco.mju_mat2Quat(q, np.ascontiguousarray(T_base_holder[:3, :3], float).flatten())
        self.model.body_pos[b] = T_base_holder[:3, 3]
        self.model.body_quat[b] = q
        mujoco.mj_forward(self.model, self.data)

    # ------------------------------------------------------------------ state
    def q(self) -> dict:
        return {n: float(self.data.qpos[a]) for n, a in self._qadr.items()}

    def qd(self) -> dict:
        return {n: float(self.data.qvel[a]) for n, a in self._dof.items()}

    def tau(self) -> dict:
        return {n: float(self.data.actuator_force[a]) for n, a in self._act.items()}

    def set_q(self, q: dict) -> None:
        for n, v in q.items():
            self.data.qpos[self._qadr[n]] = v
            self.data.qvel[self._dof[n]] = 0.0
        mujoco.mj_forward(self.model, self.data)

    def reset_robot(self) -> None:
        self.set_q({n: 0.0 for n in self.joint_names})
        self.set_targets({n: 0.0 for n in self.joint_names})

    # ------------------------------------------------------------------ control
    def set_targets(self, targets: dict) -> None:
        m = self.model
        for n, t in targets.items():
            a = self._act[n]
            if t is None:
                self._powered[n] = False
                m.actuator_gainprm[a, 0] = 0.0
                m.actuator_biasprm[a, 1] = 0.0
                m.actuator_biasprm[a, 2] = 0.0
                self.data.ctrl[a] = 0.0
            else:
                self._powered[n] = True
                m.actuator_gainprm[a, 0] = self._kp[n]
                m.actuator_biasprm[a, 1] = -self._kp[n]
                m.actuator_biasprm[a, 2] = -self._kv[n]
                self.data.ctrl[a] = t

    def powered(self, joint: str) -> bool:
        return self._powered[joint]

    def step(self) -> None:
        m, d, s = self.model, self.data, self._scratch
        s.qpos[:] = d.qpos
        s.qvel[:] = 0.0
        mujoco.mj_kinematics(m, s)
        mujoco.mj_comPos(m, s)
        mujoco.mj_rne(m, s, 0, self._grav)          # gravity only (zero velocity, zero acceleration)
        d.qfrc_applied[:] = 0.0
        for n, dof in self._dof.items():
            if self._powered[n]:
                d.qfrc_applied[dof] = self._grav[dof]
        mujoco.mj_step(m, d)

    def settle(self, seconds: float = 3.0) -> None:
        """Run the physics with the current targets until things come to rest (start / reset)."""
        for _ in range(int(round(seconds / TIMESTEP))):
            self.step()

    # ------------------------------------------------------------------ cube
    def place_cube(self, x: float, y: float, yaw_rad: float) -> None:
        self.place_cube_pose(np.array([x, y, self.cube_z]), _yaw_quat(yaw_rad))

    def place_cube_pose(self, pos, quat_wxyz) -> None:
        q = np.asarray(quat_wxyz, float)
        self.data.qpos[self._cube_q:self._cube_q + 3] = pos
        self.data.qpos[self._cube_q + 3:self._cube_q + 7] = q / np.linalg.norm(q)
        self.data.qvel[self._cube_v:self._cube_v + 6] = 0.0
        mujoco.mj_forward(self.model, self.data)

    def cube_pose(self):
        a = self._cube_q
        return self.data.qpos[a:a + 3].copy(), self.data.qpos[a + 3:a + 7].copy()

    # ------------------------------------------------------------------ sensors
    def pad_forces(self) -> list:
        """Pad forces (N) between each pad link and the cube only, model README 6.1 order / 6.2 rules."""
        m, d = self.model, self.data
        f = [np.zeros(3) for _ in range(6)]
        c6 = np.zeros(6)
        for i in range(d.ncon):
            c = d.contact[i]
            g1, g2 = c.geom1, c.geom2
            if g1 in self._pad_geoms and g2 in self._cube_geoms:
                k, sign = self._pad_geoms[g1], -1.0     # force on geom2 is +f; on the pad (geom1) -f
            elif g2 in self._pad_geoms and g1 in self._cube_geoms:
                k, sign = self._pad_geoms[g2], 1.0
            else:
                continue
            mujoco.mj_contactForce(m, d, i, c6)
            frame = c.frame.reshape(3, 3)
            f[k] += sign * (frame.T @ c6[:3])
        out = []
        for k in range(6):
            if k in THUMB_PADS:
                out.append(float(np.linalg.norm(f[k])))
            else:
                r = d.xmat[self._pad_bodies[k]].reshape(3, 3)
                out.append(max(0.0, float(-(r.T @ f[k])[0])))
        return out
