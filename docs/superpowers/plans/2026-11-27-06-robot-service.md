# 계획 5: robot_service + RViz Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** `/init` 뒤에 `/robot/grasp` 액션 하나로 잡기 체인(`jax_policy.Chain`)을 60 Hz로 실제 스택에 돌리고, 그 움직임을 MuJoCo 뷰어와 RViz2에서 본다.

**Architecture:**
- 판단 로직은 ROS 없는 `jax_robot.grasp_logic`에 둔다: 좌표 변환, 큐브 출처(vision / sim_truth / manual), 시작 자세 검사, AK45 추종 감시.
- 노드 `robot_service`는 액션 서버 + 60 Hz 타이머로 `Chain.step()`을 부르고, 결과 목표각을 `/ak45|finger|servo/command`로 보내며, 장치 노드의 `command_result`로 송신을 확인한다. 멈출 때는 **더 보내지 않는다**(can_node가 마지막 AK45 목표를 계속 재송신, 서보는 마지막 PWM 유지 = 그 자리 유지).
- 노드 `joint_state_merger`는 장치 노드 상태 셋을 `/joint_states`로 합쳐 `robot_state_publisher` → TF → RViz2 RobotModel이 움직이게 한다.
- 시험: 로직은 pytest, 노드는 vcan0 + 시뮬레이터 + 전체 스택 통합 시험(`test_init_vcan.py`와 같은 방식).

**Tech Stack:** ROS 2 Jazzy, Python(rclpy, ActionServer, MultiThreadedExecutor), `jax_policy`, RViz2(이미지에 설치됨, 커밋 9731852).

**Spec:** `docs/ARCHITECTURE.md` §5.5(워크플로우, 중단 조건), §5.2(장치 노드 결과), §5.4(init 전제), §8 안전 규칙; 계획 4 최종 리뷰의 robot_service 약속(늘어뜨린 자세에서 시작, ChainError면 마지막 정상 목표 유지, 큐브를 놓친 스텝 한도, 카메라 프레임은 자기 스탬프로); 인터페이스 `jax_interfaces/action/Grasp.action`, `msg/CubeState.msg`(커밋 9731852, 바꾸지 않음).

## Global Constraints

- 병렬 갈래: 이 계획은 갈래 A다. 갈래 B(vision_node, `src/jax_vision`)가 동시에 진행된다. **`src/jax_vision`, `src/jax_interfaces`, `docker/`는 건드리지 않는다.** vision launch를 bringup에 붙이는 일은 합칠 때 통합 담당이 한다.
- **TEST** = `JAX_BUILD_VOLUME=jax_build_robot docker compose -f docker/compose.yaml run --rm test bash -c 'scripts/build.sh && scripts/test.sh --packages-select jax_robot jax_bringup'` (빈 볼륨이면 첫 빌드가 몇 분 걸린다).
- 좌표: `Chain`은 모델 README 문서 좌표를 쓴다. `CubeState`는 `base_link` 좌표. 변환은 `jax_policy.constants.BASE_POS = (0, 0.01, -0.005)`, `BASE_YAW = -π/2`: `p_doc = Rz(BASE_YAW)·p_base + BASE_POS`. `/sim/truth/cube`(PoseStamped)는 문서 좌표 그대로다. 큐브 yaw는 90° 주기라 두 좌표에서 값이 같다(±45°로 접음).
- 관절: 장치 노드 명령은 URDF 관절 이름 + 로봇 각도(rad, 문서 부호 = robot_v3 URDF). AK45 4개는 `/ak45/command`, 손가락 6개(Isaac 7, 8, 10–13)는 `/finger/command`, 손목·RotationBody 4개(Isaac 4, 5, 6, 9)는 `/servo/command`. 매 스텝 셋 다 보낸다.
- 루프: 60 Hz `create_timer(1/60)`. 체인 시간은 스텝 수라 타이머가 늦어도 움직임만 느려진다.
- 송신 확인: 보낸 명령마다 `/{dev}/command_result`가 `accepted=True`이고 `sorted(sent_id)`가 그 장치의 기대 id와 같아야 한다. 다르거나 0.5 s 안에 결과가 없으면 중단(aborted).
- 중단 조건(하나라도 맞으면 그 스텝에서 보내기를 멈추고 결과를 낸다):
  - 취소 → `stage="canceled"`
  - `/can/status`가 ERROR, `estop == "true"`, `armed != "true"` → `aborted`
  - 명령 거부·결과 없음 → `aborted`
  - AK45 추종: |측정 − 보낸 목표| > **10°**가 **0.5 s** 이어짐(관절 하나라도) → `aborted`
  - `ChainError` → `aborted`(마지막 정상 목표 유지)
  - 큐브 측정 없음(`missing_steps`)이 **120스텝(2 s)** 을 넘음 — raise·settle·push 단계에서만. grasp·return에서는 손에 가리는 게 정상이라 체인 자체 시한(10 s / 5 s)에 맡긴다(TODO #9).
  - `Chain` 단계 `failed` → `success=False, stage="failed"`; `done` → `success=True`.
- 시작 조건(어기면 아무것도 보내지 않고 `aborted`):
  - `/can/status` 수신, OK/WARN, `armed=true`, `estop=false`
  - `/ak45/state` 4관절 측정값과 `/finger/state`·`/servo/state`(마지막 보낸 값) 10관절이 모두 0에서 **3°** 이내(늘어뜨린 자세, 체인 시작 자세)
  - 큐브: `vision`은 0.5 s 이내의 `valid` 측정, `sim_truth`는 0.5 s 이내 메시지, `manual`은 `reach_mask` 안
  - 한 번에 목표 하나: 실행 중에 온 목표는 거절(REJECT)
- 큐브 출처별 스텝 입력:
  - `vision`: 직전 틱 뒤에 새 `valid` 프레임이 왔으면 그 위치와 **그 프레임의 스탬프**, 가장 최근 프레임이 `valid=false`면 `None`, 새 프레임이 없으면 마지막 `valid` 프레임을 **원래 스탬프 그대로** 다시 넣는다(속도가 0으로 튀지 않음).
  - `sim_truth`: `/sim/truth/cube` 최신값과 그 스탬프.
  - `manual`: 위치 = 기준 (−0.285, 0.26) + (dx, dy), z 0.760. 세 손가락이 모두 0.3 N 이상 닿은 첫 스텝에 `오프셋 = 큐브 − 손끝 중점(보낸 목표 순운동학)`을 잡고, 그 뒤로는 `손끝 중점 + 오프셋`(손에 붙어 움직인다고 가정, 임시, 실물 첫 시험용).
- 압력: `/finger/pressure`의 `adc01`·`force_n`을 그대로 넘긴다. 0.5 s 넘게 안 오면 `aborted`("pressure stale").
- 피드백 10 Hz(6틱마다): `stage`, `t`, `missing_steps`.
- 커밋 메시지 끝에 `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`.

## Review Focus

1. **카메라가 큐브를 못 본 채로 잡기 요청**(`vision`인데 `/vision/cube`가 없거나 `valid=false`) → 팔을 움직이지 않고 이유와 함께 `aborted`(Task 3 `test_vision_without_cube_aborts_before_moving`).
2. **실행 중 취소**(밀어 넣기·쥐기 중) → 그 틱부터 명령이 더 나가지 않고 팔이 그 자리에 머무름(Task 3 `test_cancel_holds_pose`).
3. **장치 노드가 실행 중에 죽거나 명령을 거부** → 0.5 s 안에 `aborted`, 더 보내지 않음(Task 3 `test_device_node_lost_aborts`).
4. **실행 중 비상정지**(`/can/estop`) → 한 틱 안에 `aborted`(Task 3 `test_estop_aborts`).
5. **완료 뒤 init 없이 다시 잡기 요청**(팔이 ㄴ자) → 시작 자세 검사로 `aborted`, 움직이지 않음(Task 3 `test_second_goal_without_reinit_aborts`).

---

## 파일 구조

```
src/jax_robot/jax_robot/grasp_logic.py        좌표 변환, CubeSource(Vision/SimTruth/Manual), check_start, TrackingMonitor (ROS 없음)
src/jax_robot/jax_robot/robot_service.py      노드: /robot/grasp 액션 서버, 60 Hz 루프, 큐브 마커
src/jax_robot/jax_robot/joint_state_merger.py 노드: /ak45|finger|servo/state → /joint_states (30 Hz)
src/jax_robot/test/test_grasp_logic.py, test_joint_state_merger.py, test_grasp_vcan.py
src/jax_bringup/launch/{sim,robot}.launch.py  + robot_service, joint_state_merger, rviz2(rviz:=true)
src/jax_bringup/rviz/jax.rviz                 RobotModel, TF, 컬러 영상, 큐브 마커
```

---

### Task 1: `grasp_logic` (ROS 없음)

**Files:**
- Create: `src/jax_robot/jax_robot/grasp_logic.py`
- Modify: `src/jax_robot/package.xml`(exec_depend `jax_policy`, `visualization_msgs`)
- Test: `src/jax_robot/test/test_grasp_logic.py`

**Interfaces:**
- Produces:
  - `base_to_doc(p) -> np.ndarray(3)`, `doc_to_base(p) -> np.ndarray(3)`
  - `fold45(deg) -> float` ([−45, 45)), `yaw_deg_from_quat_wxyz(q) -> float`(세로축 회전, 접기 전)
  - `CubeSample = (stamp_s: float, pos_doc: np.ndarray | None)`
  - `class VisionCube`: `.on_msg(stamp_s, valid, pos_base, yaw_deg)`; `class SimTruthCube`: `.on_msg(stamp_s, pos_doc, quat_wxyz)`; `class ManualCube(dx, dy, yaw_deg)` — 셋 다 `.start(now_s) -> (pos_doc, yaw_deg)`(못 하면 `GraspError`), `.sample(now_s, pads_n, tip_mid) -> (stamp_s, pos_doc | None)`
  - `check_start(joint_rad: dict[str, float], tol_deg=3.0) -> str | None`(이유 또는 None; 14관절 이름 모두 있어야 함)
  - `class TrackingMonitor(limit_deg=10, hold_s=0.5)`: `.update(cmd4_rad, meas4_rad) -> str | None`(DT 단위 호출)
  - `class GraspError(Exception)`

- [ ] **Step 1: 실패하는 시험을 쓴다.**

```python
def test_frames_round_trip_and_reference():
    ref_doc = np.array([-0.285, 0.26, 0.760])
    assert np.allclose(doc_to_base(ref_doc), [-0.25, -0.285, 0.765])      # base x = world -y, base y = world x
    assert np.allclose(base_to_doc(doc_to_base(ref_doc)), ref_doc)

def test_fold45():
    assert [fold45(d) for d in (0, 44, 46, -46, 90, 135, -45)] == pytest.approx([0, 44, -44, 44, 0, -45, -45])

def test_yaw_from_quat():
    q = [math.cos(math.radians(15)), 0, 0, math.sin(math.radians(15))]   # 30 deg about z
    assert yaw_deg_from_quat_wxyz(q) == pytest.approx(30.0)

def test_vision_resends_last_valid_frame_with_its_stamp():
    v = VisionCube()
    v.on_msg(stamp_s=1.0, valid=True, pos_base=doc_to_base([-0.285, 0.26, 0.76]), yaw_deg=10.0)
    assert v.start(now_s=1.2)[1] == pytest.approx(10.0)
    s1 = v.sample(1.25, None, None); s2 = v.sample(1.27, None, None)       # no new frame between ticks
    assert s1[0] == s2[0] == 1.0 and np.allclose(s2[1], [-0.285, 0.26, 0.76])
    v.on_msg(stamp_s=1.3, valid=False, pos_base=None, yaw_deg=0.0)
    assert v.sample(1.31, None, None)[1] is None

def test_vision_start_needs_fresh_valid():
    v = VisionCube()
    with pytest.raises(GraspError, match="no cube"):
        v.start(now_s=5.0)
    v.on_msg(stamp_s=1.0, valid=True, pos_base=np.zeros(3), yaw_deg=0.0)
    with pytest.raises(GraspError, match="old"):
        v.start(now_s=1.6)

def test_manual_cube_follows_tip_after_grip():
    m = ManualCube(0.0, 0.0, 5.0)
    pos, yaw = m.start(now_s=0.0)
    assert np.allclose(pos, [-0.285, 0.26, 0.76]) and yaw == 5.0
    assert np.allclose(m.sample(0.1, np.zeros(6), np.array([-0.3, 0.27, 0.80]))[1], pos)        # not gripped yet
    grip = np.array([0, 0, 0, 0.4, 0.4, 0.4])
    m.sample(0.2, grip, np.array([-0.30, 0.27, 0.80]))                                            # offset latched
    assert np.allclose(m.sample(0.3, grip, np.array([-0.30, 0.27, 0.85]))[1], pos + [0, 0, 0.05])

def test_manual_outside_reach_rejected():
    with pytest.raises(GraspError, match="reach"):
        ManualCube(0.10, 0.0, 0.0).start(now_s=0.0)

def test_check_start():
    q = {j: 0.0 for j in JOINTS}
    assert check_start(q) is None
    q["upper_arm_to_under_arm"] = math.radians(4.0)
    assert "upper_arm_to_under_arm" in check_start(q)
    del q["upper_arm_to_under_arm"]
    assert "missing" in check_start(q)

def test_tracking_monitor_needs_persistence():
    t = TrackingMonitor()
    cmd, meas = np.zeros(4), np.radians([0, 0, 0, 11.0])
    assert all(t.update(cmd, meas) is None for _ in range(29))        # 0.48 s
    assert "AK45 4" in t.update(cmd, meas)                               # 0.5 s
    assert TrackingMonitor().update(cmd, np.radians([0, 0, 0, 9.0])) is None
```

- [ ] **Step 2: 실패를 확인한다.** Run: TEST. Expected: `ModuleNotFoundError: jax_robot.grasp_logic`.
- [ ] **Step 3: 구현한다.** `ManualCube.start`는 `jax_policy.tables.Tables.load(default_deploy_dir()).reachable(dx, dy)`로 검사한다. 기준 큐브 z = 0.760(README 10). 손끝 접촉 판정은 `jax_policy.grasp.digit_forces(p) >= 0.3`이 세 손가락 모두.
- [ ] **Step 4: 통과를 확인한다.** Run: TEST. Expected: `test_grasp_logic.py` 전부 PASS.
- [ ] **Step 5: 커밋.** `feat(jax_robot): grasp logic (frames, cube sources, start check, tracking monitor)`

---

### Task 2: `joint_state_merger` + RViz + launch

**Files:**
- Create: `src/jax_robot/jax_robot/joint_state_merger.py`, `src/jax_bringup/rviz/jax.rviz`
- Modify: `src/jax_robot/setup.py`(entry points `joint_state_merger`, `robot_service`), `src/jax_bringup/launch/{sim,robot}.launch.py`, `src/jax_bringup/setup.py`(rviz 설치), `src/jax_bringup/package.xml`(exec_depend `rviz2`), `src/jax_bringup/test/test_launch.py`
- Test: `src/jax_robot/test/test_joint_state_merger.py`

**Interfaces:**
- Produces: `/joint_states`(`sensor_msgs/JointState`, 14관절 전부, 30 Hz; 아직 값이 안 온 관절은 0), 노드 이름 `joint_state_merger`. launch 인자 `rviz`(기본 `false`).

- [ ] **Step 1: 실패하는 시험을 쓴다.**
  - `test_joint_state_merger.py`(rclpy 한 프로세스, `ROS_DOMAIN_ID`는 시험 컨테이너 것): `/ak45/state`에 AK45 4관절, `/servo/state`에 `under_arm_to_wrist_pitch`만 발행 → 1 s 안에 `/joint_states`가 14개 이름을 갖고, AK45 값과 손목 값이 들어가며 나머지는 0.
  - `test_launch.py`: 두 launch의 실행 파일 목록에 `robot_service`, `joint_state_merger`가 더해지고, `rviz2` 노드가 `IfCondition(rviz)`로 있음(조건은 평가하지 않음). `rviz/jax.rviz`가 YAML로 읽히고 Displays에 `rviz_default_plugins/RobotModel`, `TF`, `Image`(`/camera/camera/color/image_raw`), `Marker`(`/robot/cube_marker`)가 있고 Fixed Frame이 `base_link`.
- [ ] **Step 2: 실패를 확인한다.** Run: TEST. Expected: import 오류 / 목록 불일치.
- [ ] **Step 3: 구현한다.** RViz `RobotModel`은 `/robot_description` 토픽을 쓴다(robot_state_publisher가 발행). launch의 rviz2 노드는 `arguments=["-d", <share>/rviz/jax.rviz]`.
- [ ] **Step 4: 통과를 확인한다.** Run: TEST. Expected: PASS.
- [ ] **Step 5: 커밋.** `feat: joint_state_merger, RViz config, launch (robot_service, merger, rviz:=true)`

---

### Task 3: `robot_service` 노드 + 시뮬 통합 시험

**Files:**
- Create: `src/jax_robot/jax_robot/robot_service.py`
- Test: `src/jax_robot/test/test_grasp_vcan.py`

**Interfaces:**
- Consumes: Task 1 전부, `jax_policy.chain.Chain/StepInput/ChainError`, `jax_policy.kinematics.Kinematics`, `jax_policy.policy.OnnxPolicy`, `jax_policy.paths`, `jax_policy.constants.JOINTS`.
- Produces: 액션 서버 `/robot/grasp`(`jax_interfaces/action/Grasp`), `/robot/cube_marker`(`visualization_msgs/Marker`, `base_link`, 50 mm 상자, 매 틱 체인이 쓰는 큐브 위치).

- [ ] **Step 1: 실패하는 시험을 쓴다.** 스택 fixture는 `test_init_vcan.py`와 같고 `robot_service`를 더한다. 도우미 `grasp(ros, source, dx=0, dy=0, yaw=0, cancel_after_stage=None)`가 결과·피드백 목록을 돌려준다.

```python
def test_grasp_sim_truth_reaches_done(stack, ros):
    assert init(ros).success
    res, fb = grasp(ros, "sim_truth")
    assert res.success and res.stage == "done", res.message
    assert [s for i, s in enumerate(f.stage for f in fb) if i == 0 or s != fb[i - 1].stage] == \
        ["raise", "settle", "push", "grasp", "return", "done"]
    assert json.loads(res.handover_state_json)["cube_rise_m"] >= 0.04
    assert ros.cube_z() - 0.760 >= 0.10                          # /sim/truth/cube: really held up at the L

def test_grasp_manual_at_reference(stack, ros): ...              # cube placed at the reference; "manual" -> done
def test_vision_without_cube_aborts_before_moving(stack, ros): ...  # no /vision/cube publisher -> aborted "no cube", AK45 truth unchanged (< 0.5 deg) for 1 s
def test_goal_before_init_aborts(stack, ros): ...                # aborted, message mentions "armed"
def test_cancel_holds_pose(stack, ros): ...                       # cancel when stage == "push" -> stage "canceled"; joint truth moves < 1 deg over the next 1 s
def test_estop_aborts(stack, ros): ...                            # /can/estop during "raise" -> aborted within 0.1 s of the call
def test_device_node_lost_aborts(stack, ros): ...                 # kill finger_node during "raise" -> aborted within 0.6 s, message names finger
def test_second_goal_without_reinit_aborts(stack, ros): ...      # after done, a second goal -> aborted by the start check
def test_concurrent_goal_rejected(stack, ros): ...                # second goal while one runs -> goal not accepted
```

- [ ] **Step 2: 실패를 확인한다.** Run: TEST. Expected: 액션 서버 없음(`wait_for_server` 실패).
- [ ] **Step 3: `robot_service`를 구현한다.**
  - `MultiThreadedExecutor` + Reentrant 그룹. execute 콜백은 시작 조건을 검사하고 `Chain`을 만든 뒤, 60 Hz 타이머가 스텝을 돌리는 동안 `threading.Event`로 끝을 기다린다.
  - 결과 짝짓기: 명령 `header.stamp`를 키로 장치마다 기대 id(`ak45` [1–4], `finger` [0–5], `servo` [6–9])를 저장. 결과가 오면 검사하고 지운다. 0.5 s 넘은 키가 있으면 중단.
  - 상태 구독: `/can/status`, `/ak45/state`(측정, 추종 감시용), `/finger/state`, `/servo/state`, `/finger/pressure`, `/vision/cube`, `/sim/truth/cube`.
  - 멈추면 타이머 틱에서 아무것도 발행하지 않는다. `ChainError`는 로그 + `aborted`.
- [ ] **Step 4: 통과를 확인한다.** Run: TEST. Expected: PASS(시험 하나에 체인 약 16 s).
- [ ] **Step 5: 커밋.** `feat(jax_robot): robot_service (/robot/grasp action, 60 Hz chain, stop conditions); sim integration tests`

---

### Task 4: 문서 + 시연 확인

**Files:**
- Modify: `docs/ARCHITECTURE.md` §5.5(구현 메모: 인터페이스, 큐브 출처, 중단 조건, 시작 조건, RViz), §7(실행 명령), `docs/TODO.md`(#9 처리 반영, manual 출처 임시 가정 추가)

- [ ] **Step 1: 문서를 고친다.** 실행 예:
  ```
  ros2 launch jax_bringup sim.launch.py rviz:=true
  ros2 service call /init jax_interfaces/srv/Init '{skip_table_check: false}'
  ros2 action send_goal --feedback /robot/grasp jax_interfaces/action/Grasp '{cube_source: sim_truth}'
  ```
- [ ] **Step 2: 전체 시험.** Run: `JAX_BUILD_VOLUME=jax_build_robot docker compose -f docker/compose.yaml run --rm test scripts/test.sh`. Expected: `0 failures`.
- [ ] **Step 3: 커밋.** `docs: robot_service usage, stop/start conditions, RViz`

---

## 이 계획에서 정하지 않은 것

- vision launch를 bringup에 넣기, `cube_source: vision`의 시뮬 시연: 갈래 B와 합칠 때(통합 담당).
- 실물 연결(can0 설정, 모터 방향 2° 확인 도구): 다음 갈래.
