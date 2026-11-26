# 계획 2: 장치 노드 (ak45_node, finger_node, servo_node) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 로봇 각도(가상 각도, rad)로 명령을 받아 프리셋·부호로 모터 각도로 바꿔 can_node에 넘기고, 로봇 각도로 상태를 내는 장치 노드 3개를 만든다.

**Architecture:**
- 변환·검사는 ROS 없는 `jax_devices.core.DeviceCore` 하나에 두고, 노드 3개는 같은 클래스 `DeviceNode`를 다른 인자로 띄운다.
  - ak45: AK45 1–4
  - finger: 서보 0–5
  - servo: 서보 6–9
- 시험은 두 층으로 한다.
  - core는 pytest로 시험한다.
  - 노드는 시뮬레이터(sim_node) + can_node 위에서 vcan0로 통합 시험한다. 시뮬레이터가 실물 대신 프리셋·각도 정답을 준다.

**Tech Stack:** ROS 2 Jazzy, Python 3.12 (rclpy), 기존 `jax_common`, `jax_interfaces`, `jax_can`, `jax_sim`.

**Spec:** `docs/ARCHITECTURE.md` §2.1, §3, §4.1–4.3, §5.2, §8 (+ `docs/TODO.md` #1, #2, #6–8)

## Global Constraints

- 각도 식(ARCHITECTURE §3): `q = sign·(m − p)`, `m = p + sign·q`(°). 토픽의 로봇 각도는 rad, 모터 각도는 °다.
  - AK45의 p는 실행 중 받은 프리셋이다(`set_preset`, 4개).
  - 서보의 p는 `joints.yaml`의 `zero_deg`다(`set_preset`에 빈 목록을 주면 적용).
- 관절 이름은 URDF 관절 이름(`joints.yaml`의 `joint`)이다. 노드마다 자기 관절만 받는다.
- **메시지 하나라도 틀리면 통째로 거부하고 자르지 않는다.** 거부 사유:
  - 프리셋 없음
  - 다른 노드의 관절, 모르는 이름
  - 중복, 길이 불일치
  - NaN·inf
  - 관절 유효 한계 밖(`Joint.limit_deg`)
  - AK45 모터 각도 |m| > 360°
  - 서보 0–180° 밖
- 거부도 결과로 알린다. 노드마다 `/{dev}/command_result`(`jax_interfaces/CommandResult`)를 낸다.
  - 노드가 거부한 것: `accepted=false`, `reason`
  - can_node에 넘긴 것: can_node의 `/can/command_result`를 `header.stamp`로 짝지어 그대로 다시 낸다(`target`은 `ak45`|`finger`|`servo`).
  - robot_service는 `/{dev}/command_result`만 보면 된다.
- `/can/ak45/feedback`은 best-effort(SensorDataQoS)로 구독한다(계획 1 판단).
- 상태 `/{dev}/state`(JointState, rad):
  - ak45: 피드백 측정값. `age_s < 0.2`인 모터만 넣고, 속도 = ERPM / (21·36) · 2π/60.
  - finger·servo: can_node가 **실제로 보낸**(`sent_id`) 값만. 측정값이 아니다.
  - 프리셋 전에는 내지 않는다.
- 압력(finger_node): `/can/pressure_raw` → `jax_common.pressure.decode_pressure`(임시 규약, TODO #1) → `/finger/pressure`(`jax_interfaces/Pressure`: adc01 6개, force_n 6개).
  - 힘은 RA12P 곡선의 역함수(TODO #2 임시)다.
- 커밋 메시지 끝에 `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`.
- 시험: `docker compose -f docker/compose.yaml run --rm test scripts/test.sh [--packages-select …]`(이하 **TEST**).

## Review Focus

1. **다른 장치의 관절이 섞인 명령**(예: ak45_node에 손가락 관절) → 통째로 거부(Task 1 `test_rejects_other_device_joint`).
2. **영점이 ±180° 근처라 모터 각도가 ±360°를 넘는 명령** → 감싸지(wrap) 않고 거부(Task 1 `test_ak45_motor_overflow_rejected`).
3. **노드가 재시작돼 프리셋을 잃음** → 다시 `set_preset` 전까지 거부, 상태도 내지 않음(Task 1 `test_no_preset_rejects`, Task 2 `test_before_preset_rejected`).
4. **피드백이 끊긴 모터** → `/ak45/state`에서 빠진다. 오래된 값을 내지 않는다(Task 1 `test_state_from_feedback_skips_stale`).
5. **arm 전이라 can_node가 아무것도 보내지 않은 서보 명령** → `/servo/state`가 바뀌지 않는다(Task 2 `test_servo_state_only_after_sent`).

---

## 파일 구조

```
src/jax_interfaces/srv/SetPreset.srv, msg/Pressure.msg
src/jax_common/jax_common/pressure.py          + adc10_to_force_n
src/jax_devices/                               ament_python
  jax_devices/core.py                          DeviceCore, CommandError (ROS 없음)
  jax_devices/device_node.py                   DeviceNode + main_ak45 / main_finger / main_servo
  test/test_core.py, test/test_devices_vcan.py
src/jax_bringup/launch/{sim,robot}.launch.py   + 노드 3개
```

---

### Task 1: 인터페이스 + 압력 역함수 + `DeviceCore`

**Files:**
- Create: `src/jax_interfaces/srv/SetPreset.srv`, `src/jax_interfaces/msg/Pressure.msg`
- Modify: `src/jax_interfaces/CMakeLists.txt`, `src/jax_common/jax_common/pressure.py`, `src/jax_common/test/test_pressure.py`
- Create: `src/jax_devices/{package.xml,setup.py,setup.cfg,resource/jax_devices}`, `jax_devices/{__init__,core}.py`
- Test: `src/jax_devices/test/test_core.py`

**Interfaces:**
- Produces:

```
# SetPreset.srv
float64[] preset_deg   # ak45: 4 values (power-on offset of motor 1-4, deg); finger/servo: empty = use joints.yaml zero_deg
---
bool success
string message

# Pressure.msg (finger_node)
std_msgs/Header header
float32[6] adc01       # 0..1 (10-bit ADC / 1023), policy input (model README 6.3)
float32[6] force_n     # N, RA12P inverse (TODO #2 provisional)
```

```python
# jax_common/pressure.py
def adc10_to_force_n(adc10: int, rc_kohm: float = 10.0) -> float   # 0 -> 0.0; RA12P 곡선 역보간(log-log); 4000 gf 넘는 값은 4000 gf

# jax_devices/core.py
class CommandError(ValueError): ...
class DeviceCore:
    def __init__(self, table: JointTable, kind: str, ids: Sequence[int]): ...   # kind "ak45" | "servo"
    joints: tuple[Joint, ...]                    # ids 순서
    has_preset: bool
    def set_preset(self, preset_deg: Sequence[float]) -> None   # ak45: 정확히 len(ids)개, 유한; servo: 빈 목록만 → zero_deg. 아니면 ValueError
    def to_motor(self, names: Sequence[str], positions_rad: Sequence[float]) -> tuple[list[int], list[float]]   # 실패 시 CommandError
    def joint_rad(self, motor_id: int, motor_deg: float) -> float       # q = sign*(m-p), rad
    def state_from_feedback(self, ids, position_deg, speed_erpm, age_s) -> tuple[list[str], list[float], list[float]]   # age<0.2만
```

- [ ] **Step 1: 실패하는 시험 작성**

```python
# test_pressure.py 추가
def test_adc10_to_force_inverse():
    assert adc10_to_force_n(0) == 0.0
    for f in (0.2, 1.0, 2.0, 10.0):
        assert abs(adc10_to_force_n(force_to_adc10(f)) - f) / f < 0.05
    assert abs(adc10_to_force_n(1023) - 4000 * 9.80665 / 1000) < 1e-6

# test_core.py  (TABLE = jax_common config/joints.yaml)
AK = ["shoulder_pitch_to_shoulder_roll", "shoulder_roll_to_shoulder_yaw", "shoulder_yaw_to_upper_arm", "upper_arm_to_under_arm"]
def ak45(): return DeviceCore(JointTable.load(TABLE), "ak45", [1, 2, 3, 4])
def test_no_preset_rejects():             # to_motor 전 set_preset 없음 → CommandError("no preset")
def test_ak45_conversion():               # set_preset([49.3, -82.9, -165.2, -174.1]); to_motor(["upper_arm_to_under_arm"], [radians(20)]) == ([4], [-154.1]) (±1e-9)
                                          # joint_rad(4, -154.1) ≈ radians(20)
def test_servo_preset_and_conversion():   # DeviceCore(t, "servo", [6,7,8,9]); set_preset([]) ; to_motor(["hand_base_to_rotation_base"], [radians(-170)]) == ([6], [5.0])
                                          # set_preset([1.0]) → ValueError
def test_rejects_other_device_joint():    # ak45 core에 "hand_base_to_finger_1_1" → CommandError
@pytest.mark.parametrize("names,pos", [(["x"], [0.0]), (AK[:1]*2, [0.0, 0.1]), (AK[:2], [0.0]),
                                       (AK[:1], [math.nan]), (["shoulder_roll_to_shoulder_yaw"], [math.radians(60)])])
def test_whole_message_rejected(names, pos):   # 모두 CommandError
def test_ak45_motor_overflow_rejected():  # set_preset([350, 0, 0, 0]); shoulder_pitch +20° (한계 ±45 안) → 370° → CommandError
def test_servo_range_rejected():          # finger core(0-5): hand_base_to_finger_1_1 −90° 경계는 서보 0 → OK, 한계 밖 −91° → CommandError
def test_state_from_feedback_skips_stale():  # ids [1,2,3,4], age [0.01, 0.5, 0.01, inf] → names == [AK[0], AK[2]]; 속도 ERPM 7560 → 1.0472 rad/s (=10 rpm)
```

- [ ] **Step 2: 실패 확인** — `TEST --packages-select jax_interfaces jax_common jax_devices` / Expected: import 실패.
- [ ] **Step 3: 구현** — package.xml 의존 `jax_common`. `to_motor`는 모든 항목을 검사한 뒤에만 결과를 돌려준다.
- [ ] **Step 4: 통과 확인** — Expected: 새 시험 전부 PASS, 기존 시험도 PASS.
- [ ] **Step 5: Commit** — `git commit -m "feat: SetPreset/Pressure interfaces, RA12P inverse, jax_devices core"`

---

### Task 2: `DeviceNode` 3개 + 실행 구성 + 시뮬레이터 통합 시험

**Files:**
- Create: `src/jax_devices/jax_devices/device_node.py`
- Modify: `src/jax_devices/setup.py`(entry points `ak45_node`, `finger_node`, `servo_node`), `src/jax_bringup/launch/{sim,robot}.launch.py`, `src/jax_bringup/test/test_launch.py`, `src/jax_bringup/package.xml`, `docs/ARCHITECTURE.md` §5.2
- Test: `src/jax_devices/test/test_devices_vcan.py`

**Interfaces:**
- Consumes: `DeviceCore`, `adc10_to_force_n`, `decode_pressure`, can_node 토픽(계획 1), sim_node(계획 S)
- Produces (ROS):

| 노드 | 구독 | 발행 | 서비스 |
|---|---|---|---|
| `ak45_node` (AK45 1–4) | `/ak45/command`, `/can/ak45/feedback`, `/can/command_result` | `/can/ak45/command`, `/ak45/state`(피드백 받을 때마다), `/ak45/command_result` | `/ak45/set_preset` |
| `finger_node` (서보 0–5) | `/finger/command`, `/can/command_result`, `/can/pressure_raw` | `/can/servo/command`, `/finger/state`, `/finger/command_result`, `/finger/pressure` | `/finger/set_preset` |
| `servo_node` (서보 6–9) | `/servo/command`, `/can/command_result` | `/can/servo/command`, `/servo/state`, `/servo/command_result` | `/servo/set_preset` |

- 파라미터: `joints_file`(기본 `default_table_path()`).
- 명령 JointState의 `header.stamp`를 MotorCommand에 그대로 넣는다.
  - 그 stamp로 `/can/command_result`를 짝지어 `/{dev}/command_result`로 다시 낸다(`target`을 장치 이름으로 바꿔서).
  - 짝을 찾지 못한 결과는 버린다. 대기 목록은 최근 100개만 둔다.
- 서보 `/{dev}/state`는 `sent_id`에 든 관절만 마지막 값을 갱신하고, 그때마다 한 번 낸다.

- [ ] **Step 1: 실패하는 시험 작성**
  - fixture(함수 단위): `sim_node(seed=1)`, `can_node`, 장치 노드 3개를 subprocess로 띄운다(계획 S 시험 `Ros` 도우미 패턴).
  - 프리셋은 `/sim/status`의 `ak45_<id>_offset_deg`(실물에서는 init_service가 잴 값)를 쓴다.

```python
def test_before_preset_rejected():        # /ak45/command elbow → /ak45/command_result accepted False, "preset" in reason; 0.5 s 동안 /can/ak45 프레임 0x404 없음 (python-can)
def test_preset_arm_and_move_elbow():     # /ak45/set_preset(offsets) success; /can/arm; /ak45/command upper_arm_to_under_arm 20° (rad)
                                          # → /ak45/command_result accepted True sent_id [4]; 3 s 안에 /sim/truth/joint_states 팔꿈치 20° ±0.5
                                          # 그리고 /ak45/state 팔꿈치 20° ±0.5
def test_out_of_limit_rejected():         # preset 후 shoulder_roll_to_shoulder_yaw 60° → accepted False, "limit" in reason
def test_servo_and_finger():              # /servo/set_preset([]), /finger/set_preset([]), /can/arm
                                          # /servo/command under_arm_to_wrist_pitch 30° → truth 30° ±1, /servo/state 30° ±0.1
                                          # /finger/command hand_base_to_finger_1_1 10° → truth 10° ±1
def test_servo_state_only_after_sent():   # preset 후 arm 없이 /servo/command → command_result sent_id [], /servo/state 0.5 s 동안 메시지 없음
def test_pressure_topic():                # /finger/pressure 1 s 동안 8–12개, adc01·force_n 길이 6, 접촉 없으면 0
```

- [ ] **Step 2: 실패 확인** — `TEST --packages-up-to jax_devices jax_sim` / Expected: 실행 파일 없음 FAIL.
- [ ] **Step 3: `device_node.py` 구현** — 노드 하나의 클래스에 `kind`, `ids`, `dev`를 생성자로 넘긴다. `main_ak45`, `main_finger`, `main_servo`는 이 값만 다르다.
- [ ] **Step 4: bringup에 노드 3개 추가** — `test_launch.py`의 기대 실행 파일 목록에 `ak45_node`, `finger_node`, `servo_node`를 넣는다.
- [ ] **Step 5: 통과 확인** — `TEST`(전체) / Expected: 실패 0, 남은 프로세스 0, root 소유 파일 0.
- [ ] **Step 6: ARCHITECTURE §5.2에 구현 상태·토픽 표(`/{dev}/command_result` 추가) 반영 후 Commit** — `git commit -m "feat(jax_devices): ak45/finger/servo nodes with presets, results relay, pressure; sim integration tests"`
