# 웹 관제 화면 (jax_web) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A browser dashboard next to the robot: desk camera view, live 3D URDF view, one-click STOP / reset / init / grasp / cancel, motors and pressure, served offline by a `web` container on the robot PC.

**Architecture:** New ament_python package `jax_web`.
- One ROS node, `web_node`, runs rclpy on its own thread (SingleThreadedExecutor) and aiohttp on the main asyncio loop.
- ROS-free modules hold the logic: the state snapshot (`state.py`), the command gate (`commands.py`) and URDF serving (`urdf.py`). They are unit-tested without ROS.
- The browser gets one WebSocket (state out, commands in), an MJPEG stream, `/robot.urdf` and the meshes. three.js and urdf-loader are vendored.

**Tech Stack:** ROS 2 Jazzy, rclpy, aiohttp 3.10.10 (pip), OpenCV (cv2, in the image) for JPEG, xacro, three.js 0.160.0 + urdf-loader 0.12.3 (vendored ES modules), docker compose.

**Spec:** `docs/superpowers/specs/2026-11-28-web-dashboard-design.md` (mockup: `docs/superpowers/specs/2026-11-28-web-dashboard-mockup.html`)

## Global Constraints

- Address: `0.0.0.0:8080`, no login, LAN only, no internet needed at run time. Every JS/CSS asset is served from the package.
- compose service `web`:
  - image `jax:jazzy`, `network_mode: host`, `ipc: host`;
  - `FASTRTPS_DEFAULT_PROFILES_FILE=/ws/docker/fastdds_shm.xml` (it consumes the camera);
  - the docker/entrypoint.sh entrypoint, like dev/sim.
- Allowed commands, and nothing else: `stop`, `reset`, `init`, `grasp`, `cancel`.
  - `reset` and `grasp source=sim_truth` only in SIM mode.
  - SIM mode = `/sim/status` has been received within the last 2 s.
- `stop` → `/can/estop` (std_srvs/Trigger).
- `reset` → `/sim/reset` (jax_interfaces/SimReset, `random_cube: true, seed: -1`).
- `init` → `/init` (jax_interfaces/Init, `skip_table_check: false`).
- `grasp` → action `/robot/grasp` (jax_interfaces/action/Grasp: `cube_source`, `dx_m`, `dy_m`, `yaw_deg`).
- `cancel` → cancel the goal that is running.
- One grasp at a time. A second `grasp` while one runs is rejected with reason `"grasp already running"`.
- If the WebSocket client that sent the running grasp disconnects and does not reconnect within **2.0 s**, the server cancels that goal.
- State push over the WebSocket at 10–20 Hz (one JSON message per tick).
- MJPEG `GET /video.mjpg`: colour image downscaled to 640×360, 10–15 fps.
- UI copy:
  - one-word labels only: `STOP`, `리셋`, `Init`, `카메라`, `실제값`, `수동`, `잡기`, `취소`, `압력`, `AK45 1`…`AK45 4`;
  - no explanatory sentences;
  - status as coloured dots: green ok, yellow in progress/caution, red STOP/error;
  - dark background.
- Layout = mockup v3: header (status dots + STOP) / desk view | 3D view | button column / footer (4 motor tiles + pressure bars). On narrow screens (< 900 px) the two views stack and the buttons go below them.
- The web server never blocks the stack. If it dies, the robot stack is unaffected.
- Do not touch src/jax_can, src/jax_policy, src/jax_robot/jax_robot/*.py. Commit trailer: `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`.

## Review Focus

1. Double-click on 잡기, or two browsers pressing 잡기: the second is rejected with `"grasp already running"`. Test: `test_second_grasp_rejected` in Task 2.
2. The laptop closes during a grasp: cancel after 2 s, but no cancel when the client is back within 2 s. Tests: `test_disconnect_cancels_after_2s` and `test_reconnect_within_2s_keeps_goal` in Task 2.
3. The stack is not running, or a service is missing: each command answers `ok=false` with a reason within 3 s, and the server does not hang. Test: `test_command_without_stack_fails_fast` in Task 4.
4. REAL robot (no `/sim/status`): `reset` and `sim_truth` are rejected, and the UI hides 리셋 and 실제값. Tests: `test_reset_rejected_in_real` and `test_sim_truth_rejected_in_real` in Task 2; the UI check is in Task 5.
5. No camera topic: `/video.mjpg` still answers. It shows a grey placeholder frame until images arrive, and state carries `camera: false`. Test: `test_video_without_camera` in Task 4.

---

### Task 1: Package skeleton and state snapshot

**Files:**
- Create: `src/jax_web/package.xml`, `src/jax_web/setup.py`, `src/jax_web/setup.cfg`, `src/jax_web/resource/jax_web`, `src/jax_web/jax_web/__init__.py`, `src/jax_web/jax_web/state.py`
- Test: `src/jax_web/test/test_state.py`

**Interfaces:**
- Produces: class `StateModel` in `jax_web/state.py`. All inputs are plain Python values, no ROS types.
  - `on_can_status(level: int, values: dict[str, str], now: float)`
  - `on_sim_status(now: float)`
  - `on_ak45(names: list[str], pos_rad: list[float], now: float)`
  - `on_pressure(force_n: list[float], now: float)`
  - `on_vision(valid: bool, doc_xy: tuple[float, float] | None, yaw_deg: float, now: float)`
  - `on_joint_states(names: list[str], pos_rad: list[float])`
  - `on_grasp_feedback(stage: str, t: float)`
  - `on_grasp_result(success: bool, stage: str, message: str)`
  - `on_camera(now: float)`
  - `snapshot(now: float) -> dict`
- The snapshot keys are fixed for later tasks:

  | key | value |
  |---|---|
  | `mode` | `"SIM"` or `"REAL"` |
  | `can` | `{"level": "ok"/"warn"/"error"/"none", "armed": bool, "estop": bool, "motors": {"1": "None", ...}}` |
  | `ak45_deg` | `[4 floats or null]` |
  | `pressure_n` | `[6]` |
  | `grip` | `bool` (thumb + finger 1\|2 ≥ 0.3 N, ARCHITECTURE §5.5) |
  | `cube` | `{"valid": bool, "x": float, "y": float, "yaw": float}` |
  | `joints` | `{name: rad}` |
  | `grasp` | `{"running": bool, "stage": str, "t": float, "last": {"success": bool, "stage": str, "message": str} or null}` |
  | `camera` | `bool` |
  | `stale` | `{"can": bool, "ak45": bool, "pressure": bool}` (older than 1.0 s) |

- [ ] **Step 1: Write the failing tests:**
  - `test_mode_sim_only_while_sim_status_fresh`: SIM at now = t0 + 1.9, REAL at now = t0 + 2.1.
  - `test_can_motors_and_flags`: values `{"armed": "true", "estop": "false", "ak45_1": "None", "ak45_2": "NeedsRearm"}` → armed True, motors["2"] == "NeedsRearm".
  - `test_grip_rule`: pads [0.2, 0, 0, 0.2, 0, 0.3] → True. Thumb first+distal = 0.3 and finger 1 = 0.4, with indices in README 6.1 order: f1, f2, thumb first links, then distal. All 0.1 → False.
  - `test_stale_flags`: pressure older than 1.0 s → `stale.pressure` True.
  - `test_grasp_running_until_result`.
  - `test_snapshot_is_json_serialisable` (`json.dumps`).
- [ ] **Step 2:** Run `cd src/jax_web && python3 -m pytest -q test/test_state.py`. Expected: FAIL (module missing).
- [ ] **Step 3:** Implement the package files: setup.py like jax_robot's, console script `web_node = jax_web.web_node:main`, data_files including `static/` recursively. Implement `StateModel`.
- [ ] **Step 4:** Rerun the tests. Expected: PASS.
- [ ] **Step 5:** Commit `feat(jax_web): package skeleton and state snapshot`.

### Task 2: Command gate (whitelist, mode rules, one grasp, disconnect cancel)

**Files:**
- Create: `src/jax_web/jax_web/commands.py`
- Test: `src/jax_web/test/test_commands.py`

**Interfaces:**
- Consumes: `StateModel.snapshot()["mode"]` passed in as `mode: str`.
- Produces:
  - `Decision = dataclass(ok: bool, action: str, args: dict, reason: str)`.
  - `class CommandGate`:
    - `check(cmd: dict, mode: str, client_id: str, now: float) -> Decision`. `cmd = {"cmd": str, ...}`. `action` is one of `stop`, `reset`, `init`, `grasp`, `cancel`.
    - `grasp_started(client_id: str)`
    - `grasp_ended()`
    - `client_connected(client_id: str, now: float)`
    - `client_disconnected(client_id: str, now: float)`
    - `due_cancel(now: float) -> bool`: true once, when the grasping client has been gone for ≥ 2.0 s.
  - grasp args: `source` in {`vision`, `sim_truth`, `manual`}; `dx`, `dy` floats within ±0.3 m and `yaw` within ±45, manual only.
- [ ] **Step 1: Write the failing tests:**
  - `test_unknown_command_rejected`: `{"cmd": "arm"}` → ok False, reason contains "not allowed".
  - `test_reset_rejected_in_real`.
  - `test_sim_truth_rejected_in_real`.
  - `test_second_grasp_rejected`: reason `"grasp already running"`.
  - `test_manual_needs_numbers_in_range`: dx 0.5 → False.
  - `test_stop_always_allowed`: during a grasp, in REAL, from any client → ok.
  - `test_disconnect_cancels_after_2s`: `due_cancel` False at +1.9 s, True at +2.0 s, then False.
  - `test_reconnect_within_2s_keeps_goal`.
- [ ] **Step 2:** Run them. Expected: FAIL.
- [ ] **Step 3:** Implement `CommandGate` (pure Python, time passed in).
- [ ] **Step 4:** Rerun the tests. Expected: PASS.
- [ ] **Step 5:** Commit `feat(jax_web): command gate`.

### Task 3: URDF and meshes for the browser

**Files:**
- Create: `src/jax_web/jax_web/urdf.py`
- Test: `src/jax_web/test/test_urdf.py`

**Interfaces:**
- Produces:
  - `build_urdf(xacro_args: dict[str, str]) -> str`: run xacro on `$(jax_description share)/urdf/jax.urdf.xacro`. Rewrite every `package://<pkg>/<path>` and `file://` mesh URI to `/meshes/<pkg>/<path>`.
  - `mesh_path(pkg: str, rel: str) -> str | None`: resolve inside `get_package_share_directory(pkg)`. Return None for `..` escapes, missing files, or extensions other than `.dae`, `.stl`, `.obj`, `.png`, `.jpg`.
- [ ] **Step 1: Write the failing tests:**
  - `test_urdf_has_14_movable_joints`: revolute + continuous + prismatic count == 14.
  - `test_mesh_uris_rewritten`: no `package://` is left, and every mesh filename starts with `/meshes/`.
  - `test_mesh_path_rejects_escape`: `mesh_path("jax_description", "../../etc/passwd")` is None.
  - `test_mesh_path_resolves_one_real_mesh`: use the first mesh URI from the built URDF.
- [ ] **Step 2:** Run them inside the test container. xacro and the shares are needed:
  `JAX_BUILD_VOLUME=jax_build_web docker compose -f docker/compose.yaml run --rm -e ROS_DOMAIN_ID=92 test scripts/test.sh --packages-select jax_web`.
  Expected: FAIL.
- [ ] **Step 3:** Implement with `xacro.process_file(path, mappings=xacro_args).toxml()`. Rewrite URIs with ElementTree.
- [ ] **Step 4:** Rerun. Expected: PASS.
- [ ] **Step 5:** Commit `feat(jax_web): URDF and mesh serving`.

### Task 4: web_node: ROS wiring and HTTP/WebSocket server

**Files:**
- Create: `src/jax_web/jax_web/web_node.py`
- Modify: `src/jax_web/package.xml` (exec_depends: rclpy, sensor_msgs, std_srvs, diagnostic_msgs, visualization_msgs, jax_interfaces, jax_description, xacro, cv_bridge if used)
- Test: `src/jax_web/test/test_web_vcan.py`

**Interfaces:**
- Consumes: `StateModel` (Task 1), `CommandGate` and `Decision` (Task 2), `build_urdf` and `mesh_path` (Task 3).
- Produces HTTP routes:
  - `GET /` → `static/index.html`;
  - `GET /static/*`;
  - `GET /robot.urdf`;
  - `GET /meshes/{pkg}/{path}` (404 when `mesh_path` returns None);
  - `GET /video.mjpg` (multipart/x-mixed-replace);
  - `GET /ws`.
- WebSocket:
  - server → client `{"type": "state", ...snapshot}` at 15 Hz;
  - client → server the command dict;
  - server → client `{"type": "reply", "cmd": str, "ok": bool, "message": str}`.
- `main(args=None)`: parameters `port` (8080) and `xacro_args` (string `"k:=v k2:=v2"`, default empty).
- Subscriptions:

  | topic | type | QoS |
  |---|---|---|
  | `/can/status` | DiagnosticArray | |
  | `/sim/status` | DiagnosticArray | |
  | `/ak45/state` | JointState | |
  | `/finger/pressure` | jax_interfaces/Pressure | |
  | `/vision/cube` | CubeState | sensor-data |
  | `/joint_states` | JointState | |
  | `/robot/cube_marker` | Marker | |
  | `/camera/camera/color/image_raw` | Image | sensor-data; keep only the latest frame, encode JPEG at most 15 fps |

- Threading: rclpy `SingleThreadedExecutor` spins on a daemon thread. aiohttp runs on the main asyncio loop.
  - Commands use `client.call_async()` / `ActionClient.send_goal_async()`, and the handler polls `future.done()` with `await asyncio.sleep(0.02)` up to **3.0 s** (service) or until the goal is accepted (action), then replies.
  - The grasp result is delivered to all clients as a `reply` with `cmd: "grasp_result"`.
  - A 10 Hz asyncio task calls `CommandGate.due_cancel(now)` and cancels the goal.
- The vision cube goes from base_link to the doc frame with `jax_robot.grasp_logic.base_to_doc` (import, do not copy).
- [ ] **Step 1: Write the failing integration tests.** The stack is started the way `src/jax_robot/test/test_grasp_vcan.py` starts it (sim_node + can_node + device nodes + description + init_service + robot_service + joint_state_merger), plus `web_node` on port 18080. Use aiohttp's client.
  - `test_state_stream_10hz`: at least 20 state messages in 2.0 s; `mode == "SIM"`.
  - `test_init_then_grasp_sim_truth_done`: send `init` → reply ok; send `grasp source=sim_truth` → `grasp_result` with `success: true` within 40 s.
  - `test_urdf_and_one_mesh_served`: 200, and a mesh fetch is 200.
  - `test_video_frames`: read the first two JPEG parts within 5 s.
  - `test_video_without_camera`: `web_node` alone, no sim → the first part arrives within 2 s.
  - `test_command_without_stack_fails_fast`: `web_node` alone → `init` reply `ok: false` within 3.5 s.
- [ ] **Step 2:** Run them via the TEST command. Expected: FAIL (no node).
- [ ] **Step 3:** Implement `web_node.py`.
- [ ] **Step 4:** Rerun. Expected: PASS.
- [ ] **Step 5:** Commit `feat(jax_web): web_node (ROS bridge, WebSocket, MJPEG, URDF)`.

### Task 5: The page (mockup v3, live)

**Files:**
- Create:
  - `src/jax_web/jax_web/static/index.html`, `style.css`, `app.js` (WebSocket, state → DOM, buttons);
  - `view3d.js` (three.js scene: URDF, table box at the sim table size `TABLE_CENTER (-0.625, 0, 0.715)` / `TABLE_HALF (0.40, 0.60, 0.02)` from jax_sim.world, cube boxes 50 mm, camera frustum from `camera_info` and TF sent in state);
  - `static/vendor/` (three 0.160.0 `three.module.js`, `OrbitControls.js`, `ColladaLoader.js`, `STLLoader.js`, urdf-loader 0.12.3 `URDFLoader.js` with its LICENSE files; an import map in index.html).
- Modify: `src/jax_web/jax_web/state.py` and `test_state.py`: add `camera_pose` (position + quaternion in base_link, from TF `base_link → camera_color_optical_frame`) and `cube_used` (from `/robot/cube_marker`) to the snapshot, with a test that both serialise.
- [ ] **Step 1:** Extend the state tests for `camera_pose` and `cube_used`, and run them. Expected: FAIL.
- [ ] **Step 2:** Implement the state additions (the TF lookup in web_node at 2 Hz). Run the tests. Expected: PASS.
- [ ] **Step 3:** Build the page to the Global Constraints layout and copy.
  - `수동` reveals three number inputs (dx, dy, yaw).
  - 리셋 and 실제값 are hidden when `mode == "REAL"`.
  - STOP is always enabled. While the WebSocket is down it gets a blinking red outline, and the whole page dims under a "연결 끊김" bar. That bar is the one allowed sentence.
  - The stage bar has 6 segments (raise, settle, push, grasp, return, done).
  - Replies show for 4 s in one line under the buttons.
- [ ] **Step 4:** Verify live.
  - Start the sim demo (SETUP §7) and `web_node`, then open Chrome on the host at `http://localhost:8080`.
  - Press 리셋 → Init → 잡기 (카메라) and watch the 3D arm move and the stage bar fill to done.
  - Save screenshots of the idle, grasping and done states to `/home/bit/orca/workspaces/jax/_coord/web/`.
  - Also check a 600 px wide window (stacked layout).
- [ ] **Step 5:** Commit `feat(jax_web): dashboard page with desk and 3D views`.

### Task 6: Container, docs, full suite

**Files:**
- Modify:
  - `docker/Dockerfile`: `pip install aiohttp==3.10.10`, beside onnxruntime;
  - `docker/compose.yaml`: service `web` per Global Constraints. Command: `scripts/build.sh && source /build/install/setup.bash && ros2 run jax_web web_node`;
  - `docs/SETUP.md` (§7: `docker compose up web`, the URL);
  - `docs/HANDOFF.md` (what works);
  - `docs/ARCHITECTURE.md` (node list: web_node, its topics and the command whitelist).
- [ ] **Step 1:** Rebuild the image (`docker compose -f docker/compose.yaml build`). Check `python3 -c "import aiohttp; print(aiohttp.__version__)"` prints 3.10.10.
- [ ] **Step 2:** `docker compose -f docker/compose.yaml up -d web` beside the sim demo, using the demo's own volume. Load the page and repeat the Task 5 Step 4 flow once.
- [ ] **Step 3:** Run the whole suite once (TEST command without the package filter). Expected: all pass. List any failure with its message.
- [ ] **Step 4:** Commit `feat(docker): web service; docs for the dashboard`.
