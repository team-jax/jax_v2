// 3D view in base_link (z up): the robot from /robot.urdf moved by state.joints, the table (/scene.json), the seen
// cube (green), the cube the chain uses (orange) and the camera's view pyramid (TF + camera_info).
import * as THREE from 'three';
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js';
import { ColladaLoader } from 'three/examples/jsm/loaders/ColladaLoader.js';
import { STLLoader } from 'three/examples/jsm/loaders/STLLoader.js';
import URDFLoader from '/static/vendor/urdf-loader/URDFLoader.js';

const FRUSTUM_M = 1.0;                  // pyramid depth along the optical axis
const GREEN = 0x35c27a, ORANGE = 0xff9a2e, BLUE = 0x5aa2ff;

// The arm's parts are near-black (diffuse 0.1): lifted to mid grey so they read on the dark background.
function lighten(root) {
  const hsl = {};
  root.traverse((o) => {
    for (const m of [].concat(o.material || [])) {
      if (m.color && m.color.getHSL(hsl).l < 0.3) m.color.setHSL(hsl.h, hsl.s, 0.38);
    }
  });
}

export class View3D {
  // opts.ghost: also draw a translucent blue copy of the robot (the control page's slider targets, setGhost)
  constructor(el, opts = {}) {
    this.el = el;
    this.wantGhost = !!opts.ghost;
    this.ghost = null;
    this.ghostJoints = null;
    this.cubeHalf = 0.025;
    this.renderer = new THREE.WebGLRenderer({ antialias: true });
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    this.renderer.setClearColor(0x17191c);
    el.appendChild(this.renderer.domElement);

    const scene = this.scene = new THREE.Scene();
    this.camera = new THREE.PerspectiveCamera(40, 1, 0.02, 20);
    this.camera.up.set(0, 0, 1);
    this.camera.position.set(1.6, -1.9, 1.95);      // the head's top (base z 1.48) is in view
    scene.add(new THREE.HemisphereLight(0xdde3ea, 0x2a2d33, 2.2));
    const sun = new THREE.DirectionalLight(0xffffff, 1.6);
    sun.position.set(1.5, -1.0, 3.0);
    scene.add(sun);
    const grid = new THREE.GridHelper(3, 30, 0x2a2e34, 0x202328);
    grid.rotation.x = Math.PI / 2;      // XY plane, floor
    scene.add(grid);

    this.controls = new OrbitControls(this.camera, this.renderer.domElement);
    this.controls.target.set(-0.05, -0.2, 0.9);
    this.controls.update();
    this.controls.addEventListener('change', () => this.draw());

    this.seen = this.cube(GREEN);
    this.used = this.cube(ORANGE);
    this.frustum = new THREE.LineSegments(new THREE.BufferGeometry(),
      new THREE.LineBasicMaterial({ color: BLUE, transparent: true, opacity: 0.7 }));
    this.frustum.visible = false;
    scene.add(this.frustum);
    this.frustumKey = '';
    this.robot = null;

    new ResizeObserver(() => this.resize()).observe(el);
    this.resize();
    this.loadScene();
    this.loadRobot();
  }

  cube(color) {
    const box = new THREE.Mesh(new THREE.BoxGeometry(1, 1, 1),
      new THREE.MeshStandardMaterial({ color, transparent: true, opacity: 0.85 }));
    box.visible = false;
    this.scene.add(box);
    return box;
  }

  async loadScene() {
    try {
      const s = await (await fetch('/scene.json')).json();
      this.cubeHalf = s.cube_m / 2;
      for (const b of [this.seen, this.used]) b.scale.setScalar(s.cube_m);
      if (s.table) {
        const [hx, hy, hz] = s.table.half;
        const t = new THREE.Mesh(new THREE.BoxGeometry(2 * hx, 2 * hy, 2 * hz),
          new THREE.MeshStandardMaterial({ color: 0x2b2f35, roughness: 0.9 }));
        t.position.set(...s.table.center);
        this.table = t;
        this.tableZ = t.position.z;
        this.setTable(this.tableDz || 0);
        t.visible = !this.selected;
        this.scene.add(t);
      }
    } catch (e) { /* no table drawn */ }
    this.draw();
  }

  async loadRobot() {
    try {
      const text = await (await fetch('/robot.urdf')).text();
      const manager = new THREE.LoadingManager();
      manager.onLoad = () => { this.makeGhost(); this.draw(); };
      const loader = new URDFLoader(manager);
      loader.loadMeshCb = (path, mgr, done) => {
        if (/\.dae$/i.test(path)) {
          // URDF meshes are in their link frame: undo ColladaLoader's Z_UP -> Y_UP turn (vertex data unchanged)
          new ColladaLoader(mgr).load(path, (dae) => { dae.scene.rotation.set(0, 0, 0); lighten(dae.scene); done(dae.scene); },
            undefined, (err) => done(null, err));
        } else if (/\.stl$/i.test(path)) {
          new STLLoader(mgr).load(path, (g) => done(new THREE.Mesh(g, new THREE.MeshStandardMaterial({ color: 0x9aa3ad }))),
            undefined, (err) => done(null, err));
        } else {
          done(null, new Error('no loader: ' + path));
        }
      };
      this.robot = loader.parse(text);
      this.scene.add(this.robot);
      if (this.joints) this.update({ joints: this.joints });
    } catch (e) { /* the rest of the scene still shows */ }
  }

  makeGhost() {
    if (!this.wantGhost || this.ghost || !this.robot) return;
    const mat = new THREE.MeshStandardMaterial({ color: BLUE, transparent: true, opacity: 0.32, depthWrite: false });
    this.ghost = this.robot.clone();          // URDFRobot.copy rebuilds its joint map; geometry is shared
    this.ghost.traverse((o) => { if (o.isMesh) { o.material = mat; o.renderOrder = 1; } });
    this.ghost.visible = false;
    this.scene.add(this.ghost);
    if (this.ghostJoints) this.setGhost(this.ghostJoints);
  }

  // joints: {name: rad} for every joint to show, or null to hide the copy; only: show just what this joint moves
  setGhost(joints, only = null) {
    this.ghostJoints = joints;
    if (!this.ghost) return;
    this.ghost.visible = !!joints;
    if (joints) {
      const part = only && this.ghost.joints[only];
      this.ghost.traverse((o) => { if (o.isMesh) o.visible = !part; });
      if (part) part.traverse((o) => { if (o.isMesh) o.visible = true; });
    }
    if (joints) for (const [name, v] of Object.entries(joints)) {
      const j = this.ghost.joints[name];
      if (j) j.setJointValue(v);
    }
    this.draw();
  }

  // Show which motor is meant: its own part in orange, its axis and a ring whose arrow is the + direction (drawn through
  // everything). zoom: also bring the camera to it. null = nothing selected.
  select(name, zoom = false) {
    if (this.robot && name !== this.selected) {
      for (const [o, m] of this.tinted || []) o.material = m;
      if (this.gizmo) this.gizmo.removeFromParent();
      this.tinted = []; this.gizmo = null; this.selected = name;
      const j = name && this.robot.joints[name];
      if (this.table) this.table.visible = !j;            // the hanging hand is behind the table's edge
      this.frustum.visible = !j && !!this.frustumKey;
      if (j) {
        const own = (o) => { for (const c of o.children) if (!c.isURDFJoint) { if (c.isMesh) this.tinted.push([c, c.material]); own(c); } };
        own(j);
        const mat = this.pickMat = this.pickMat || new THREE.MeshStandardMaterial({ color: ORANGE, emissive: ORANGE, emissiveIntensity: 0.35 });
        for (const [o] of this.tinted) o.material = mat;
        this.gizmo = this.ring(this.size(name));
        this.gizmo.quaternion.setFromUnitVectors(new THREE.Vector3(0, 0, 1), j.axis.clone().normalize());
        j.add(this.gizmo);
      }
    }
    if (zoom && name) this.zoomTo(name);
    this.draw();
  }

  setTarget(p) {                             // where the cube will be put: an orange wire cube (base_link), null = none
    if (!this.target) {
      const g = new THREE.EdgesGeometry(new THREE.BoxGeometry(1, 1, 1));
      this.target = new THREE.LineSegments(g, new THREE.LineBasicMaterial({ color: 0xff9f0a }));
      this.scene.add(this.target);
    }
    this.target.visible = !!p;
    if (p) { this.target.position.set(...p); this.target.scale.setScalar(2 * (this.cubeHalf || 0.025)); }
    this.draw();
  }

  setTable(dz) {                             // the drawn table at the entered height
    this.tableDz = dz;
    if (this.table) { this.table.position.z = this.tableZ + dz; this.draw(); }
  }

  // the servos' angles are what was sent, not measured: grey while the STM does not answer
  handUnknown(v) {
    const j = this.robot && this.robot.joints.under_arm_to_wrist_pitch;
    if (!j || (!v && !this.greyed)) return;
    const sel = this.selected;
    if (v) {
      const mat = this.greyMat = this.greyMat || new THREE.MeshStandardMaterial({ color: 0x4a4f57, transparent: true, opacity: 0.55 });
      const fresh = [];
      j.traverse((o) => { if (o.isMesh && o.renderOrder !== 10 && o.material !== mat && o.material !== this.pickMat) fresh.push(o); });
      if (!fresh.length) return;
      this.greyed = (this.greyed || []).concat(fresh.map((o) => [o, o.material]));
      for (const o of fresh) o.material = mat;
    } else {
      if (sel) this.select(null);
      for (const [o, m] of this.greyed) o.material = m;
      this.greyed = null;
      if (sel) this.select(sel);
    }
  }

  size(name) { return /shoulder|upper_arm_to/.test(name) ? 0.11 : /wrist|rotation_base$/.test(name) ? 0.055 : 0.032; }

  ring(r) {
    const g = new THREE.Group(), m = new THREE.MeshBasicMaterial({ color: 0xffd23e, depthTest: false, transparent: true });
    const arc = new THREE.Mesh(new THREE.TorusGeometry(r, r * 0.06, 10, 48, Math.PI * 1.5), m);
    const tip = new THREE.Mesh(new THREE.ConeGeometry(r * 0.2, r * 0.45, 16), m);
    tip.position.set(0, -r, 0);                      // the arc's end (270 deg), pointing on along + (counter-clockwise about z)
    tip.rotation.z = -Math.PI / 2;
    const pin = new THREE.Mesh(new THREE.CylinderGeometry(r * 0.04, r * 0.04, r * 2.6, 8), m);
    pin.rotation.x = Math.PI / 2;
    g.add(arc, tip, pin);
    g.traverse((o) => { o.renderOrder = 10; });
    return g;
  }

  zoomTo(name) {
    const j = this.robot && this.robot.joints[name];
    if (!j) return;
    const p = j.getWorldPosition(new THREE.Vector3()), d = this.size(name) * 11 + 0.15;
    const dir = new THREE.Vector3(-0.8, -0.5, 0.3).normalize();      // from the robot's right and front: nothing in between
    const t0 = this.controls.target.clone(), c0 = this.camera.position.clone();
    const c1 = p.clone().addScaledVector(dir, d), start = performance.now(), run = this.zoomRun = (this.zoomRun || 0) + 1;
    const step = (now) => {
      if (run !== this.zoomRun) return;
      const k = Math.min(1, (now - start) / 250), e = k * (2 - k);
      this.controls.target.lerpVectors(t0, p, e);
      this.camera.position.lerpVectors(c0, c1, e);
      this.controls.update();
      this.draw();
      if (k < 1) requestAnimationFrame(step);
    };
    requestAnimationFrame(step);
  }

  resize() {
    const w = this.el.clientWidth, h = this.el.clientHeight;
    if (!w || !h) return;
    this.renderer.setSize(w, h, false);
    this.camera.aspect = w / h;
    this.camera.updateProjectionMatrix();
    this.draw();
  }

  update(s) {
    if (s.joints) {
      this.joints = s.joints;
      if (this.robot) for (const [name, v] of Object.entries(s.joints)) {
        const j = this.robot.joints[name];
        if (j) j.setJointValue(v);
      }
    }
    if (s.cube) {
      const c = s.cube;
      this.seen.visible = !!(c.valid && c.base);
      if (this.seen.visible) {
        this.seen.position.set(...c.base);
        this.seen.quaternion.setFromAxisAngle(new THREE.Vector3(0, 0, 1), c.yaw * Math.PI / 180);
      }
    }
    if ('cube_used' in s) {
      this.used.visible = !!s.cube_used;
      if (s.cube_used) {
        this.used.position.set(...s.cube_used.p);
        this.used.quaternion.set(...s.cube_used.q);
      }
    }
    if (s.stm) this.handUnknown(s.stm.lost || s.stm.was_lost);
    if ('camera_pose' in s) this.updateFrustum(s.camera_pose);
    this.draw();
  }

  updateFrustum(cp) {
    if (!cp || !cp.K) { this.frustum.visible = false; return; }
    const key = JSON.stringify(cp);
    if (key === this.frustumKey) return;
    this.frustumKey = key;
    const K = cp.K, d = FRUSTUM_M;
    const corners = [[0, 0], [K.w, 0], [K.w, K.h], [0, K.h]].map(([u, v]) =>
      new THREE.Vector3((u - K.cx) / K.fx * d, (v - K.cy) / K.fy * d, d));   // optical: x right, y down, z ahead
    const o = new THREE.Vector3();
    const pts = [];
    for (let i = 0; i < 4; i++) pts.push(o, corners[i], corners[i], corners[(i + 1) % 4]);
    this.frustum.geometry.dispose();
    this.frustum.geometry = new THREE.BufferGeometry().setFromPoints(pts);
    this.frustum.position.set(...cp.p);
    this.frustum.quaternion.set(...cp.q);
    this.frustum.visible = !this.selected;
  }

  draw() {
    if (this.pending) return;
    this.pending = true;
    requestAnimationFrame(() => {
      this.pending = false;
      this.renderer.render(this.scene, this.camera);
    });
  }
}
