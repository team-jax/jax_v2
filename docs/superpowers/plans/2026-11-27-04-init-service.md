# 계획 3: init_service Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** `/init` 서비스 하나로 다음을 안전하게 끝낸다: 상태 확인 → 정지 확인 → 책상 높이 검사 → 프리셋 3개 → arm → AK45 제자리 유지 → 서보 시작 자세.

**Architecture:**
- 판단 로직은 ROS 없는 `jax_robot.init_logic`에 둔다(피드백 창 분석, 프리셋 유지/측정 결정, 뎁스→책상 높이).
- 노드 `init_service`는 토픽·서비스를 엮기만 한다(MultiThreadedExecutor + Reentrant 그룹으로 서비스 안에서 기다림).
- 시험은 로직을 pytest로, 노드를 vcan0 + 시뮬레이터 + can_node + 장치 노드 + robot_state_publisher 위에서 통합으로 한다.

**Tech Stack:** ROS 2 Jazzy, Python (rclpy, tf2_ros, numpy), 기존 패키지 전부.

**Spec:** `docs/ARCHITECTURE.md` §5.4 (1–9단계), §8; `docs/TODO.md` #5; 시뮬 설계 §5.

## Global Constraints

- `/init`(`jax_interfaces/srv/Init`)이 하는 일, 순서 고정:
  1. `/can/status`가 OK/WARN이어야 한다. ERROR(bus-off, error-passive, link-down)면 거부한다.
  2. AK45 4대 모두 피드백이 신선하고(`age_s < 0.1`), 에러 0, 온도 < 60 ℃여야 한다.
  3. **정지 창 1.0 s**(50 Hz 피드백): 모터마다 위치 최대−최소 < 0.2°, |ERPM| < 100.
  4. 책상 높이: 뎁스 + TF로 d = 어깨 피치축 z(`base_link`에서 1.2125 m, URDF) − 책상 윗면 z(`base_link`)를 구한다. |d − 0.4725| ≤ 0.010 m가 아니면 거부한다. `skip_table_check=true`면 건너뛰고 `table_d_m = NaN`.
  5. AK45 프리셋은 모터마다 정한다.
     - init이 그 모터의 프리셋을 이미 갖고 있고 `/can/status`의 `ak45_<id>`가 `None` 또는 `EStop`이면 **유지**한다(재부팅 없음).
     - 아니면(`NotArmed`, `NeedsRearm`) 정지 창 평균으로 **측정**한다.
     - `NoFeedback`, `MotorError`, `OverTemp`면 거부한다.
     - 측정은 팔이 늘어진 자세(로봇 0°)라는 전제를 쓴다.
  6. `/ak45/set_preset`(4개), `/finger/set_preset([])`, `/servo/set_preset([])`.
  7. `/can/arm`.
  8. `/ak45/command`: 4관절을 **지금 측정된 로봇 각도**로 보낸다(제자리 유지). `/ak45/command_result`에서 `sent_id == [1,2,3,4]`인지 확인한다.
  9. `/finger/command`, `/servo/command`: 서보 10관절을 0 rad로 보낸다(시작 자세, 한 번에 점프). 결과에서 모두 보냈는지 확인한다.
- 1–4 중 하나라도 실패하면 아무것도 바꾸지 않고 거부한다(프리셋·arm 없음). 7 뒤에 실패하면 `/can/estop`을 부르고 거부한다.
- 각 대기에는 시한이 있다(서비스 5 s, 결과 2 s, 뎁스 2 s). 시한을 넘으면 그 단계 이름을 넣어 거부한다.
- 뎁스 → 책상 높이:
  - 정렬 뎁스(16UC1 mm)와 `camera_info` K를 쓴다. `base_link → camera_color_optical_frame`은 TF로 얻는다.
  - 점을 `base_link`로 옮긴 뒤 z ∈ [0.4, 1.1] m인 점만 쓴다(바닥·스탠드 위쪽 제외).
  - 5 mm 간격 히스토그램의 최빈 구간 ±5 mm 점들의 중앙값을 책상 z로 본다.
  - 그 점들이 유효 픽셀의 10 % 미만이면 "table not seen"으로 거부한다.
- 커밋 메시지 끝에 `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`. 시험: **TEST** = `docker compose -f docker/compose.yaml run --rm test scripts/test.sh`.

## Review Focus

1. **init 중에 팔이 움직임**(사람이 건드림) → 측정하지 않고 거부, 아무것도 바꾸지 않음(Task 1 `test_window_moving_rejected`).
2. **에러 중인 모터가 있는 상태로 init** → 어떤 모터인지 이유에 넣어 거부(Task 2 `test_init_refuses_motor_error`).
3. **재부팅 없이 팔을 움직인 뒤 다시 init** → 프리셋 유지, 팔은 그 자리에 머무름(Task 2 `test_reinit_keeps_presets_without_reboot`).
4. **모터가 재부팅된 뒤 다시 init** → 그 모터만 새로 측정(Task 1 `test_plan_presets`, Task 2 `test_reinit_after_reset_measures`).
5. **카메라가 책상을 못 봄**(뎁스 없음/전부 0) → "table not seen"으로 거부(Task 1 `test_table_not_seen`).

---

## 파일 구조

```
src/jax_interfaces/srv/Init.srv
src/jax_robot/                       ament_python
  jax_robot/init_logic.py            analyze_window, plan_presets, table_d_from_depth (ROS 없음)
  jax_robot/init_service.py          노드
  test/test_init_logic.py, test/test_init_vcan.py
src/jax_bringup/launch/{sim,robot}.launch.py   + init_service
```

### Task 1: `Init.srv` + `init_logic`

**Interfaces (Produces):**

```
# Init.srv
bool skip_table_check
---
bool success
string message
float64[] ak45_preset_deg
float64 table_d_m          # NaN if skipped
```

```python
@dataclass
class Sample:  # one Ak45Feedback message
    position_deg: list[float]; speed_erpm: list[float]; age_s: list[float]; error: list[int]; temperature_c: list[int]

def analyze_window(samples: list[Sample]) -> tuple[list[float] | None, str]
    # (motor 1–4 평균 위치, "") 또는 (None, 이유). 이유에 모터 번호.
    # 검사 순서: 샘플 < 20개 → "too few feedback samples"; age ≥ 0.1 → "motor N: no feedback";
    # error ≠ 0 → "motor N: error E"; temp ≥ 60 → "motor N: temperature T"; 범위 ≥ 0.2° 또는 |ERPM| ≥ 100 → "motor N: moving"
def plan_presets(status: dict[int, str], old: dict[int, float] | None, measured: list[float] | None)
    -> tuple[list[float] | None, list[int], str]     # (프리셋 4개, 새로 측정한 모터, 이유)
def table_d_from_depth(depth_mm: np.ndarray, K: np.ndarray, T_base_optical: np.ndarray) -> tuple[float | None, str]
    # d (m) = 1.2125 − 책상 z(base). 실패하면 (None, "table not seen ...")
```

- [ ] **Step 1: 실패하는 시험 작성** (`test_init_logic.py`)

```python
def test_window_ok_averages():            # 50개, 위치 [10.0±0.05 잡음, …], ERPM 0 → 평균 ±0.01, 이유 ""
def test_window_moving_rejected():        # 모터 3 위치가 창 동안 0.3° 변함 → (None, "motor 3: moving")
def test_window_errors():                 # 샘플 10개 → "too few"; 모터 2 age 0.5 → "motor 2: no feedback"; 모터 1 error 7 → "motor 1: error 7"; 모터 4 temp 60 → "motor 4: temperature 60"
def test_plan_presets():
    # 첫 init: status 전부 "NotArmed", old None, measured m → (m, [1,2,3,4], "")
    # 재부팅 없음: status 전부 "None", old o → (o, [], "")  (measured None이어도 됨)
    # 모터 2만 재부팅: {1:"None",2:"NeedsRearm",3:"EStop",4:"None"}, old o, measured m → ([o1,m2,o3,o4], [2], "")
    # "MotorError"/"NoFeedback"/"OverTemp" 하나라도 → (None, [], "motor N: <block>")
    # 측정이 필요한데 measured None → (None, [], "motor N needs a new preset but the arm is not still")
def test_table_d_from_sim_depth():
    # jax_sim World + SimCamera(optical_pose_world)로 렌더한 뎁스(큐브 기준 위치), K = [[615,0,424],[0,615,240],[0,0,1]],
    # T_base_optical = jax_description 사슬(테스트에서 urdf_parser로 계산) → d = 0.4725 ±0.005
def test_table_not_seen():                # 뎁스 전부 0 → (None, "table not seen…")
```

- [ ] **Step 2: 실패 확인** — `TEST --packages-select jax_interfaces jax_robot` / Expected: import 실패.
- [ ] **Step 3: 구현** — `jax_robot` 패키지(의존: numpy, jax_interfaces; 시험 의존: jax_sim, jax_description).
- [ ] **Step 4: 통과 확인** — Expected: 6개 PASS.
- [ ] **Step 5: Commit** — `feat(jax_robot): Init.srv and init logic (feedback window, presets, table height)`

### Task 2: `init_service` 노드 + bringup + 통합 시험

**Interfaces (Produces):** 노드 `init_service`, 서비스 `/init`. 구독:
- `/can/status`(reliable)
- `/can/ak45/feedback`(SensorDataQoS)
- `/camera/camera/aligned_depth_to_color/image_raw`, `/camera/camera/color/camera_info`(SensorDataQoS)
- TF(`tf2_ros.Buffer`)

호출·발행: `/ak45|finger|servo/set_preset`, `/can/arm`, `/can/estop`, `/ak45|finger|servo/command`. 결과 확인은 `/{dev}/command_result`를 stamp로 짝짓는다.

- [ ] **Step 1: 실패하는 시험 작성** (`test_init_vcan.py`)
  - fixture: sim_node(seed 1), can_node, 장치 노드 3개, robot_state_publisher(jax_description), init_service.

```python
def test_init_from_power_on():            # /init → success; ak45_preset_deg ≈ /sim/status 영점 ±0.15; table_d_m ≈ 0.4725 ±0.005
                                          # 이후 /can/ak45/feedback commandable 전부 True; 2 s 동안 /sim/truth AK45 4관절 |q| < 1° (유지 중)
def test_init_refuses_motor_error():      # /sim/fault 2 error 7 → /init 실패, "motor 2" in message; /can/ak45/feedback commandable 전부 False(무장 안 함)
def test_reinit_keeps_presets_without_reboot():   # init → /ak45/command 팔꿈치 20° → 다시 init → 프리셋 같음(±1e-9), 팔꿈치 20° ±0.5 유지
def test_reinit_after_reset_measures():   # init → /sim/reset → (1 s 뒤) 다시 init → success, 프리셋 ≈ 새 영점 ±0.15, commandable 전부 True
def test_skip_table_check():              # skip_table_check=true → success, table_d_m is NaN
```

- [ ] **Step 2: 실패 확인** — Expected: 실행 파일 없음.
- [ ] **Step 3: 구현** — 서비스 콜백에서 단계마다 시한 안에서 기다린다. 결과는 위 Global Constraints 순서대로 낸다.
- [ ] **Step 4: bringup** — `sim.launch.py`·`robot.launch.py`에 `init_service`를 추가하고 `test_launch.py` 기대 목록을 갱신한다.
- [ ] **Step 5: 통과 확인** — `TEST` 전체 / Expected: 실패 0, 남은 프로세스 0, root 소유 파일 0.
- [ ] **Step 6: ARCHITECTURE §5.4 구현 상태 + 재-init 규칙 반영 후 Commit** — `feat(jax_robot): init_service (/init) with re-init rules and table check; sim integration tests`
