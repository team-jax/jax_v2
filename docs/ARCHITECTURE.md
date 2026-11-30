# JAX v2 ROS 2 아키텍처 (초안, 확인 대기)

> 작성 2026-11-26. 사용자 요구사항을 정리한 문서이며 **아직 승인 전**이다.
> 표기: **[요구]** 사용자가 정한 것 / **[제안]** 내가 제안한 것(승인 필요) / 미정 항목은 [`TODO.md`](TODO.md).
> 참고: v1 = `team-jax/jax_ros2`, 모델 = `team-jax/JaxIsaacLab/artifacts/deploy_2026-11-05`(이하 "모델 README").

---

## 1. 목표와 범위

- 사용자가 "잡기"를 명령하면 카메라로 큐브를 찾고, 모델(정책 + 스크립트 체인)로 집어 올려 ㄴ자 자세에서 넘겨줄 상태까지 간다. **[요구]**
- 모든 노드는 ROS 2 Jazzy 도커 컨테이너에서 실행한다. **[요구]**
- 하드웨어: AK45-36 4개(팔), 서보 10개(손목·손가락, STM32가 PWM으로 변환), 압력 센서 6개(STM32), Intel RealSense 뎁스 카메라 1대.

## 2. 전체 구성

```
                         ┌──────────────────────── robot_service ────────────────────────┐
  사용자 ──Grasp 명령──▶ │ 상태머신(체인) + 모델(grasp_lift_25550) + 조회표 + 순운동학/IK │
                         └───┬───────────────┬──────────────┬───────────────▲─────────────┘
                 /ak45/command│  /finger/command│  /servo/command│   상태·큐브    │
                 (로봇 각도)  ▼  (로봇 각도)    ▼  (로봇 각도)   ▼               │
                         ak45_node       finger_node      servo_node     vision_node ◀── RealSense
                        (프리셋·가상각) (프리셋·압력)   (프리셋·가상각)   (/vision/cube)
                              │ ▲             │ ▲             │
              /can/ak45/command│ │feedback     │ │pressure_raw  │ /can/servo/command
                (모터 각도)    ▼ │             ▼ │              ▼
                         ┌─────────────────────── can_node ───────────────────────┐
                         │  SocketCAN 소켓을 가진 유일한 프로세스. 인코딩·검증·감시   │
                         └──────────────────────────┬─────────────────────────────┘
                                                    │ can0 (1 Mbps)
                            AK45 ×4 (확장 ID)  ·  STM32 (표준 ID) → 서보 10 + 압력 6

  init_service ──(/init 서비스)──▶ ak45_node·finger_node·servo_node·can_node 프리셋/활성화
```

| 노드 | 역할 | 근거 |
|---|---|---|
| `can_node` | 실제 SocketCAN 제어. 안정성 최우선 | [요구] |
| `ak45_node` | AK45 4개: 프리셋(현재 모터 각도 = 로봇 0°)과 가상 각도 | [요구] |
| `finger_node` | 손가락 서보: 프리셋과 가상 각도. 압력 센서도 여기서 올림 | [요구], 압력 담당은 [제안] |
| `servo_node` | 손목 서보: 프리셋과 가상 각도 | [요구] |
| `vision_node` | RealSense로 책상 위 큐브의 x, y, z, orient | [요구] |
| `init_service` | 각 모터의 현재 각도를 0°로 보고 시작 준비 | [요구] |
| `robot_service` | 잡기 명령 대기 → 로봇 상태·큐브·모델 반환값 조율 | [요구], 모델을 이 노드 안에서 실행 [요구(검토 중이라 하심)] |
| `web_node` | 브라우저 관제 화면(`http://<로봇 PC>:8080`): 상태·카메라·3D 보기, 정해진 명령 5개만 전달 | [요구 2026-11-28], §5.6 |

### 2.1 계층을 나눈 이유 [제안]

| 계층 | 아는 것 | 모르는 것 |
|---|---|---|
| `can_node` | CAN ID, 바이트 배치, 모터 기준 각도 범위, 버스 상태, **모터 보호**(arm·비상정지·피드백 감시·에러/과열 차단·자세 유지 재송신) | 프리셋, 로봇 각도 |
| `ak45/finger/servo_node` | 프리셋, 부호, 로봇 각도 ↔ 모터 각도 변환, 관절 한계 | CAN 바이트 |
| `robot_service` | 체인, 모델, 관측·행동, 좌표계 | 모터 종류, 프리셋 |

프로토콜 지식과 모터 보호는 `can_node`에만, 각도 기준은 장치 노드에만 둔다. 모터 보호를 `can_node`에 두는 이유: 버스에 쓰는 유일한 곳이라 토픽 직접 발행으로도 우회할 수 없고, 장치 노드가 죽어도 자세 유지 재송신이 계속되며, 피드백을 가장 먼저 받는다(2026-11-26 사용자 확인). 그래서 어느 한쪽을 고쳐도 다른 쪽을 건드리지 않는다.

---

## 3. 각도 체계

세 가지 각도를 구분한다. **[요구: 프리셋과 가상 각도]**

| 이름 | 뜻 | 단위 | 어디서 쓰나 |
|---|---|---|---|
| 모터 각도 `m` | 모터가 CAN으로 주고받는 값. AK45는 **전원이 켜진 위치가 0°** | ° | `can_node` ↔ 장치 노드 |
| 프리셋 `p` | 로봇 0°일 때의 모터 각도 | ° | 장치 노드 내부 |
| 로봇 각도 `q` (가상 각도) | 모델 README의 관절 각도(문서 부호 규약) | rad (토픽), ° (로그) | 장치 노드 ↔ `robot_service` |

```
q = sign · (m − p)          # 피드백 → 로봇 각도
m = p + sign · q            # 로봇 각도 → 명령
```

- **AK45:** `p`는 `init_service`가 실행 중에 잰다(피드백 평균). 전원을 끄면 사라지므로 전원을 켤 때마다 init을 한다.
- **서보:** 피드백이 없어서 실행 중에 잴 수 없다. `p`는 설정 파일의 고정 보정값(v1의 `zero_deg`)이고, 서보의 "현재 각도"는 **마지막으로 보낸 값**이다.
- `sign`: 실물 모터 방향과 모델 규약이 반대인 관절은 −1이다. 값은 v1을 따른다(§4.3).
- **범위 검사는 두 번 한다.**
  - 장치 노드: 로봇 각도 `q`를 관절 한계(모델 README 5.1)로 검사한다.
  - `can_node`: 모터 각도 `m`을 프로토콜 한계로 검사한다(AK45 ±360°, 서보 0–180°).
  - 둘 다 넘으면 **자르지 않고 거부**한다. v1 라이브러리는 아무 경고 없이 잘랐는데, 프리셋이 있으면 의도와 전혀 다른 위치로 가기 때문이다.
- AK45의 모터 쪽 원점 설정 명령(모드 5, SET_ORIGIN)은 쓰지 않는다. 소프트웨어 프리셋은 모터에 아무것도 쓰지 않아 되돌리기 쉽다. **[제안]**

---

## 4. CAN 프로토콜 (사용자 제공 + v1 확인)

| 항목 | AK45 (팔 4개) | 서보 (손목·손가락 10개) | 압력 센서 |
|---|---|---|---|
| 받는 쪽 | 모터가 직접 | STM32 → PWM | STM32가 보냄 |
| 프레임 | 확장 29비트 | 표준 11비트 | 표준 11비트 |
| 명령 ID | `(4 << 8) \| 번호` = 0x401–0x404 | 0x005 | — |
| 명령 데이터 | int32 빅엔디언, 각도 × 10000 | `[서보 번호][각도×10 H][L]`, 0–1800 | — |
| 피드백 ID | `(0x29 << 8) \| 번호` = 0x2901–0x2904 | 없음 | 0x006, 100 ms마다 6바이트 |
| 피드백 데이터 | int16 위치 × 0.1°, int16 속도 × 10 ERPM, int16 전류 × 0.01 A, int8 온도, uint8 에러 | — | 바이트 배치 미정 → [TODO](TODO.md) #1 |
| 예 | `cansend can0 00000401#000DBBA0` (1번 90°) | `cansend can0 005#030320` (3번 80°) | |

v1 대비 고칠 점 (`can_node`에 반영):
1. AK45 각도 인코딩은 **double로 계산하고 반올림**한다. v1은 float로 계산한 뒤 버림을 해서 실측으로 10°가 99981(9.998°)로 나갔다.
2. 수신은 `poll()`에 타임아웃을 두어 종료 신호에 항상 깨어나게 한다. v1은 블로킹 `read`라서 피드백이 끊긴 상태에서는 종료되지 않았다.
3. 실제로 있는 ID(AK45 1–4)에만 보낸다. v1은 종료할 때 ID 1–6에 브레이크를 보냈다.
4. 버스 에러 프레임을 받아서 bus-off, error-passive, ACK 에러를 감시한다(v1 `ak45_can`과 같다).

### 4.1 서보 번호 [서보 0~5는 실물 배선, 2026-11-22/28 / 6~9는 v1 표 2026-11-26]

| 서보 번호 | v1 이름 | 모델(Isaac) 관절 | 담당 노드 |
|---|---|---|---|
| 0 | F1_1 | 7 (가운데 첫 마디) | finger_node |
| 1 | F2_1 | 8 (옆 첫 마디) | finger_node |
| 2 | F3_1 | 12 (엄지 첫 마디) | finger_node |
| 3 | F1_2 | 10 (가운데 끝 마디) | finger_node |
| 4 | F2_2 | 11 (옆 끝 마디) | finger_node |
| 5 | F3_2 | 13 (엄지 끝 마디) | finger_node |
| 6 | F_ROT | 9 (RotationBody, MG90S) | servo_node |
| 7 | W_X | 6 (손 비틀기, MG996R), 부호 −1: 2026-11-30 서보 교체 뒤 반대로 돎(사용자, 실물) | servo_node |
| 8 | W_YAW | **4 (아래팔 비틀기)** 실물 2026-11-29 | servo_node |
| 9 | W_PITCH | **5 (손목 꺾기)**, 부호 −1, 실물 2026-11-29: 9번 명령에 이 관절이 움직임 | servo_node |

- 근거: 서보 0~5는 실물 배선(사용자 확인 2026-11-22, 11-28). 엄지 = URDF Finger_3, 가운데 = Finger_1, 옆 = Finger_2는 가정(A3에서 확인). 서보 6~9는 v1 `calibration.json`(팀 이름 = 자식 링크 기준)을 모델 README 5.1의 대응표로 옮긴 것.
- 실물 첫 시험 때 서보 번호마다 작은 각도를 보내 축이 맞는지 확인한다(모델 README 13.16).

### 4.2 AK45 번호 [요구: v1 표 그대로, 2026-11-26]

| AK45 번호 | v1 이름 | 모델(Isaac) 관절 |
|---|---|---|
| 1 | shoulder_roll | 0 어깨 피치 |
| 2 | shoulder_yaw | 1 어깨 롤 (부호 반대) |
| 3 | upper_arm_roll | 2 어깨 요 |
| 4 | elbow | 3 팔꿈치 |

### 4.3 회전 방향(부호)과 영점 [요구: v1 참고 2026-11-26, 실물 A3 2026-11-28]

값은 `src/jax_common/config/joints.yaml`. 처음엔 v1 `arm_control/calibration.json` 값(전부 +1, 영점 90°)이었고, 실물 A3 로 확인한 것만 바꿨다.

| 모터 | 관절 (Isaac) | sign (v1) | 영점 |
|---|---|---|---|
| AK45 1, 3, 4 | 0, 2, 3 | +1 (실물 A3 확인 2026-11-28) | 프리셋 (init이 실행 중에 잼) |
| AK45 2 | 1 | **−1** (실물 A3 2026-11-28: +1 이면 모델과 반대) | 프리셋 |
| 서보 0–2 (손가락 첫 마디) | 7, 8, 12 | +1 (방향 맞음) | 90° (v1, 실측 예정) |
| 서보 3–5 (손가락 둘째 마디) | 10, 11, 13 | +1 (방향 맞음) | **0°** (서보 0° = 곧게, 실측 2026-11-28) |
| 서보 6 (F_ROT) | 9 | +1 (방향 맞음) | 175° |
| 서보 7–9 (손목) | 6, 5, 4 | +1 (미확인) | 90° (미확인) |

- **AK45_3 은 +1 이 맞았다** — v1 실측(시뮬 규약) −1 과 다르다. v1 과 jax_v2 의 부호 규약이 달라 v1 값은 옮기지 않는다.
- 손목 7~9 (A3 2026-11-28): 9 는 + 에서 손목이 뒤로 꺾이고 8 은 오른쪽으로 꺾인다(모델은 9 = 아래팔 롤, 8 = 손목 피치) → 영점 문제로 보고 미확인, 7 은 안 움직임(배선 확인 중). [TODO](TODO.md) #6–8.

---

## 5. 노드 상세

### 5.1 `can_node` — 안정성 최우선 **[요구: C++(rclcpp)]**

> 구현: 계획 1(`src/jax_can`), vcan0 시험 완료(gtest 24개 + 통합 pytest 18개, 2026-11-26). **실물 미시험.** 실행: `ros2 launch jax_can can.launch.py can_interface:=can0`. 피드백이 끊겼다 다시 들어온 AK45는 다시 `/can/arm` 전까지 막힌다(전원이 다시 켜졌으면 영점이 달라짐).
> - 모터 에러 코드(스톨·과전류 등)가 한 번이라도 오면 목표를 지우고, 에러가 풀려도 다시 `/can/arm` 전까지 막는다(옛 자세로 스스로 돌아가지 않게, 2026-11-26 리뷰 결정).
> - 인터페이스가 없거나 **내려가 있으면** 시작하지 않는다(종료 코드 1). 실행 중 링크가 내려가면 `/can/status`가 ERROR(`link-down`).
> - 단일 실행 보장은 네트워크 네임스페이스 단위의 abstract unix socket(`@jax_can_<iface>`)으로 한다. `/tmp` 잠금 파일은 컨테이너마다 달라 막지 못한다.
> - 송신 허용 목록(확장 0x401–0x404 길이 4, 표준 0x005 길이 3)을 `SocketCan::send()`가 강제한다.
> - 수신 스레드는 DDS에 쓰지 않는다(파싱과 상태 갱신만). `/can/pressure_raw`는 별도 스레드가 낸다(§7.1, 2026-11-27).
> - AK45 유지 재송신은 전용 스레드(`PeriodicThread`, steady clock 10 Hz, rclcpp 타이머와 같은 규칙)가 한다. 이 스레드는 `Ak45Guard`와 CAN 소켓만 쓰고 rclcpp·DDS는 부르지 않으므로, executor 스레드의 DDS 쓰기가 멈춰도(§7.1) 재송신은 멈추지 않는다. 새 명령의 "목표 저장 + 송신"과 재송신의 "목표 읽기 + 송신"은 한 잠금으로 묶어, 옛 목표가 새 목표 뒤에 나가지 않는다. 시험: `test_can_node_dds_stall.py`에서 송신을 1 s마다 0.4 s 붙잡아도 재송신 간격이 최대 0.100 s(바꾸기 전 0.481 s)였다(2026-11-27).

- **SocketCAN 소켓은 이 프로세스 하나만 연다.** v1과 같이 파일 잠금으로 이중 실행을 막는다.
- **수신:** 0x2901–0x2904(확장)와 0x006(표준)만 받는다(커널 필터). 나머지는 버린다.
- **송신 허용 목록:** 확장 0x401–0x404, 표준 0x005만 보낸다. 다른 ID는 코드에서 만들 수 없게 한다.
- **입력 검사:** 형식이 틀린 메시지(NaN, 범위 밖, 모르는 번호)는 **통째로 거부**하고 이유를 로그로 남긴다.
- **무장 상태(armed):**
  - 시작은 `DISARMED`이고, 이 상태에서는 AK45 위치 명령을 보내지 않는다.
  - `init_service`가 `/can/arm`을 불러야 `ARMED`가 된다.
  - 이유: 프리셋 전에 위치 명령이 나가면 AK45가 전원을 켠 위치(0°)로 돌아간다.
- **AK45 유지 재송신:** 마지막으로 받은 목표를 10 Hz로 다시 보낸다(v1과 같다). 재송신이 멈추면 모터가 버티는 힘을 놓는다. 장치 노드가 죽어도 팔은 마지막 자세를 유지한다.
- **모터별 차단 (v1 S2–S4와 같다):**
  - 피드백이 200 ms 넘게 없으면 그 모터에는 명령을 보내지 않는다.
  - 에러 코드가 0이 아니면 보내지 않는다.
  - 온도가 상한 이상이면 보내지 않는다. 한 번 걸리면 재시작 전까지 풀리지 않는다.
- **버스 감시:** bus-off나 error-passive가 되면 `/can/status`에 알리고 `robot_service`가 체인을 멈추게 한다.
- **송신 실패:** `ENOBUFS` 등은 세어서 진단에 올린다. 재시도는 다음 주기의 최신 값으로 대신한다(오래된 명령은 쌓지 않는다).
- **비상정지·종료 [요구: 마지막 위치 유지, 2026-11-26]:**
  - 비상정지(`/can/estop`, `std_srvs/Trigger`)는 새 AK45·서보 목표를 막고, AK45에는 **마지막 목표를 계속 재송신**한다.
  - 해제는 다시 init(arm)을 거친다.
  - Current Brake 0A(힘 풀기)는 보내지 않는다.
  - 주의: `can_node` 프로세스가 끝나면 재송신이 멈춰 모터가 명령 타임아웃으로 힘을 놓는다. 종료 전에 사람이 팔을 받친다.
- **발행/구독**

| 토픽·서비스 | 형식 | 방향 |
|---|---|---|
| `/can/ak45/command` | `jax_interfaces/MotorCommand` (번호, **모터 각도 °**) | ak45_node → |
| `/can/ak45/feedback` | `jax_interfaces/Ak45Feedback` (번호별 모터 각도, 속도, 전류, 온도, 에러, 수신 시각) | → ak45_node, init_service |
| `/can/servo/command` | `jax_interfaces/MotorCommand` (서보 번호, **서보 각도 °**) | finger_node, servo_node → |
| `/can/pressure_raw` | `jax_interfaces/PressureRaw` (0x006 데이터 그대로, 해석은 finger_node. TODO #1) | → finger_node |
| `/can/command_result` | `jax_interfaces/CommandResult` (명령마다 1개: 형식 통과 여부, 실제로 보낸 id, 이유) | → 장치 노드, robot_service |
| `/can/status` | `diagnostic_msgs/DiagnosticArray` | → 모두 |
| `/can/arm` | `std_srvs/Trigger` (무장만. 해제 기능은 두지 않는다: 실수로 해제하면 팔이 떨어진다) | init_service → |
| `/can/estop` | `std_srvs/Trigger` | robot_service, 사람 → |
| `/can/release` | `std_srvs/Trigger` | 사람(페이지 "힘 풀기") → AK45 목표를 버리고 arm을 푼다(모터가 놓음). 상태 `Released`: 다음 Init은 팔이 0° 근처(10°, 3번 20°)면 새로 재고 아니면 영점 유지, 그 사이 재부팅한 모터만 `NotArmed`. 스펙 2026-11-29-stop-recovery |

### 5.2 `ak45_node` / `finger_node` / `servo_node` [요구 + 세부 제안]

> 구현: 계획 2(`src/jax_devices`), 시뮬레이터 위 통합 시험 완료(2026-11-27). **실물 미시험.**
> - 명령 관절 이름은 URDF 관절 이름(`joints.yaml`의 `joint`). 노드마다 자기 관절만 받고, 하나라도 틀리면 통째로 거부한다.
> - **`/{dev}/command_result`**(`CommandResult`): 명령마다 정확히 하나, 호출자의 헤더 그대로. 장치 노드의 거부 / can_node 결과 중계 / can_node가 0.5 s 안에 답하지 않으면 거부. can_node로 보내는 MotorCommand의 `header.frame_id`에 노드 고유 키(`<dev>:<seq>`)를 넣어 짝짓는다(같은 스탬프·0 스탬프여도 섞이지 않음). robot_service는 이 토픽만 본다.
> - 서보 노드(finger·servo)도 `set_preset`(빈 목록 = `joints.yaml` 영점) 전에는 명령을 받지 않는다. init_service가 시점을 정한다.
> - 서비스 이름: `/ak45/set_preset`, `/finger/set_preset`, `/servo/set_preset`(`jax_interfaces/SetPreset`).

공통:
- `/{ak45,finger,servo}/command`(`sensor_msgs/JointState`, 관절 이름, **로봇 각도 rad**)를 받는다.
- 관절 한계를 검사하고, `m = p + sign·q`로 바꿔 `/can/.../command`로 보낸다.
- `/{ak45,finger,servo}/state`(`JointState`, 로봇 각도 rad)를 발행한다.
  - AK45는 측정값이다(피드백 → `q = sign·(m − p)`).
  - 서보는 **마지막으로 보낸 값**이다.
- 서비스 `~/set_preset`: AK45는 init이 잰 값으로 프리셋을 정한다. 서보는 설정 파일 값을 다시 읽는다.
- 프리셋이 없는 동안에는 명령을 거부한다.

| 노드 | 관절 | 추가 |
|---|---|---|
| `ak45_node` | Isaac 0–3 | 피드백 위치·속도를 로봇 각도로 발행 |
| `finger_node` | Isaac 7, 8, 10–13 (서보 0–5) | 압력 6개를 `/finger/pressure`로 발행: 정책 입력용 0–1 값과 힘 N(보정표)을 둘 다. **0x006 바이트 배치는 미정**([TODO](TODO.md) #1)이라 파싱은 함수 하나로 분리하고 형식이 정해지면 채운다 |
| `servo_node` | Isaac 4, 5, 6, 9 (서보 9, 8, 7, 6, §4.1) | — |

### 5.3 `vision_node` [요구 + 세부 제안]

> 구현: 계획 6(`src/jax_vision`), 시뮬레이터 위 시험 완료(2026-11-27). **실물 미시험.**
> - 방법: 큐브 윗면 ArUco 마커(`DICT_4X4_50` id 0, 40 mm, TODO #12 임시값 → 노드 파라미터)의 꼭짓점(`CORNER_REFINE_CONTOUR`) + 마커 안쪽 정렬 뎁스 중앙값 + TF `base_link ← 컬러 광학 좌표` → 마커 중심. 꼭짓점을 그 높이의 수평면에 되투영해 yaw를 구하고, 큐브 중심은 마커 중심에서 base z로 25 mm 아래다. PnP는 쓰지 않는다: 이 거리에서 40 mm 마커는 약 40 px라 PnP 거리가 15–24 mm 틀리거나 거울 해로 뒤집힌다(2026-11-27 합성 실험).
> - 잰 최대 오차(시뮬 5자세, 자세마다 1.5 s): 위치 1.44 mm, 각도 0.22°. 기준 ≤ 3 mm, ≤ 1.5°(학습 허용치 ±5 mm, ±3°의 절반, 나머지는 실물 외부 보정 몫).
> - 무효 규칙(`valid=false`, position 0, confidence 0, 지난 값을 내지 않음): 마커 못 봄(가려짐 포함), 꼭짓점이 화면 가장자리 4 px 안, ID 0 마커가 둘 이상, 마커 안쪽 뎁스가 절반 미만, 되투영한 변이 사양 ±20 % 밖, 마커 중심이 책상 윗면 + 25 mm 아래 또는 + 0.30 m 위(가짜 마커·바닥 반사), 큐브 중심이 놓는 범위(README 10) + 5 cm 밖, 기울기 13° 초과(손 안에서 기운 큐브는 위치가 25 mm·sin(기울기)만큼 틀어짐), camera_info 또는 TF 없음. 컬러와 뎁스 짝(stamp, slop 20 ms)마다 하나를 내고, `header.stamp`는 컬러 stamp다. `confidence`는 마커 안쪽에서 뎁스가 있는 픽셀 비율이다(확률 아님).
> - 실행: `ros2 launch jax_vision vision.launch.py`(bringup 연결은 합칠 때). 실물 RealSense 드라이버는 `align_depth.enable:=true`가 필요하다(정렬 뎁스 토픽이 없으면 `/vision/cube`도 없다). 렌즈 왜곡은 무시하고 K만 쓴다(`camera_info.d`가 0이 아니면 한 번 경고).
> - 전송 주의: 848×480 영상(1.2 MB)은 Fast DDS 기본 공유 메모리 세그먼트(512 KB)보다 커서 UDP로 가고, 호스트가 바쁘면 best-effort 프레임이 무더기로 빠진다(부하 25에서 100장 중 40장 도착). 시험은 `src/jax_vision/test/fastdds_shm.xml`(16 MB 세그먼트)로 막았다. 스택에서는 영상 길(카메라 → vision_node)만 `docker/fastdds_shm.xml`을 쓰고 나머지는 UDP다(§7.1).

> - 카메라만 확인(2026-11-29): `jax_bringup camera.launch.py`(드라이버 + TF + vision_node, CAN 없음; 드라이버 액션은 `jax_bringup.camera` 하나를 `robot.launch.py`와 같이 쓴다) + `ros2 run jax_vision camera_check`(읽기 전용, 표 + JSON). 장착 자세 없이 스트림과 마커를 판정하고, **정렬 뎁스의 책상 평면**으로 카메라 피치·롤을 잰다(`jax_vision.tilt`; IMU가 아니다, D415에는 IMU가 없다). 결과는 사람이 넣을 `JAX_XACRO_ARGS` 한 줄로만 나오고 실행 중인 TF·제어 경로에는 손대지 않는다. 시뮬(TF와 2.3° 다른 자세로 그림)에서 기울기 오차 0.03°. 사용법·출처 표: SETUP §11.

- 입력: RealSense 컬러 + 정렬된 뎁스.
- 처리: 책상 위 50 mm 큐브를 검출하고 3D 중심과 세로축 각도를 구한다. 카메라 → 로봇 좌표 외부 보정값은 파라미터로 받는다.
- 출력 `/vision/cube` (`jax_interfaces/CubeState`):

| 필드 | 내용 |
|---|---|
| `header.stamp` | 영상 촬영 시각 |
| `position` | 큐브 중심, `header.frame_id` = **`base_link`**, m. 문서 좌표 변환은 robot_service가 한다(2026-11-27 정의) |
| `yaw` | 세로축 회전, 위에서 보아 반시계 +, −45° – +45°로 접음 |
| `valid`, `confidence` | 검출 성공 여부, 신뢰도 |

- 주기: 카메라 프레임(30 Hz 또는 60 Hz)마다 발행한다.
- 정책은 손가락으로 쥐는 동안에도 60 Hz로 큐브 위치를 받는다. 가려진 구간에서는 `valid=false`를 보내고, 어떻게 메울지는 `robot_service`가 정한다.
- 카메라는 **Intel RealSense D415**다(2026-11-28 사용자 결정; 그 전 D455, 아래 "D455 기록"). 모델 기본값은 로봇 **머리**다(2026-11-29, robot_v4 URDF): `camera_mount:=custom`, `camera_parent:=Head_1`, xyz (−0.000195, −0.124773, 1.396037), rpy (0, 65°, −90°). 컬러 광학 원점은 base (0.0241, −0.1364, 1.3383), 광축은 수평 아래 **65°**, 머리 yaw −2.38°만큼 base −y에서 벗어남. **실물 보정은 아직이다** → [TODO](TODO.md) #3–5. 스탠드 가운데의 **홀더**(robot_v3 링크 `Holder`)는 `camera_mount:=holder`로 남아 있다(기울기만 조절, 기본 45°).
  - **머리 자리의 근거(2026-11-29)**: robot_v4 URDF(`models/robot_v4`, 출처·이유는 그 `SOURCE.md`)에는 카메라 링크가 **없다**. `Head_1` 메시의 눈 슬롯이 D415 모양으로 파여 있어 메시에서 구했다: 슬롯 면의 법선이 25.003°/64.997°(축 65.0°), 마주 보는 면 간격이 24.24 mm(케이스 높이 23.0)와 20.35 mm(깊이 20.05), realsense2_description의 실제 D415 메시는 **이 자세에서만** 머리와 겹침 0(옆으로 0.5 mm 또는 피치 5°만 달라도 겹침; 케이스의 직육면체로는 둥근 모서리 때문에 최대 3.8 mm 겹치므로 상자로 판단하면 안 됨), 컬러·IR 시야를 머리가 가리는 픽셀 0 %(대조: 위·뒤를 보는 자세는 95–100 %). 좌우 위치는 머리의 대칭면. 목은 URDF에서 고정이라 실물 목의 각도(사용자: 25°)가 다르면 피치도 같이 다르다.
  - **팔은 robot_v3 그대로**이고 v4에서는 목·머리(`Neck_base_1_1`, `Neck_base_2_1`, `NECK`, `Head_1`)만 빌드 때 꺼낸다(`gen_head_xacro.py`). v4 팔은 AK45_2 축이 반대이고 손이 4.7–5.6 mm 달라 쓰면 안 된다(`models/robot_v4/SOURCE.md`). 시뮬레이터(`jax_sim.head`)는 머리를 **그리기만** 한다(접촉·질량 없음, 물리는 그대로). 실물에서 팔과 머리·목이 부딪히지 않는지 따로 확인했다: 164칸 잡기 동작 전체에서 움직이는 링크와 머리·목의 최소 거리 105 mm(볼록 껍데기라 보수적), 2026-11-29.
  - **링크 이름**(팀 코멘트 2026-11-29: 인식이 안 되거나 문제가 생기면 **먼저 링크 이름을 의심할 것**): robot_v3 접미사 없음(`Shoulder_Roll`), 1109 원본은 `_1`(`Shoulder_Roll_1`), **v4 팔은 `_3`**(`Shoulder_Roll_3`), v4 목·머리는 `_1`/없음(`Head_1`, `NECK`). 관절 이름은 세 모델이 같다. 틀린 이름(`camera_parent:=Head_3`)은 robot_state_publisher가 거부하고, 시뮬레이터(`model_frames`)와 웹(`build_urdf`)도 `jax_common.urdf_links`가 후보를 알려 주며 거부한다(전에는 웹이 아무 말 없이 깨진 모델을 냈다).
  - **임시 자리 기록**(2026-11-27/28, 머리 URDF 전): 팔 어깨 하우징 꼭대기를 회전점으로 한 목 25° + 0.09 m, 광축 55°, 원점 (−0.2374901, −0.0356438, 1.3315678): 164칸 중 158칸. 실제 목 자리가 아니었다. `JAX_XACRO_ARGS`로 같은 값을 주면 다시 쓸 수 있다.
  - **카메라 위치는 로봇 모델(`jax_description`, URDF/xacro)에 링크로 넣는다**(2026-11-26 사용자 결정). vision_node는 TF로 큐브를 로봇 좌표로 바꾸고, 시뮬레이터와 RViz도 같은 모델을 쓴다. 따로 노는 설정 파일은 두지 않는다.
  - **xacro 인자** — 설정은 env **`JAX_XACRO_ARGS`** 하나(`"camera_mount:=holder camera_pitch_deg:=55"`, 비우면 xacro 기본값; 2026-11-28, `jax_common.xacro_args`). 읽는 곳: `description.launch.py`(robot_state_publisher, 런치 인자 `xacro_args`의 기본값), sim_node(같은 이름의 파라미터가 있으면 그 위에 덮고 env와 다르면 경고), web_node(`/robot.urdf`). compose가 dev·robot·sim·web 서비스에 넘긴다. 형식이 틀리거나 없는 인자 이름이면 셋 다 거부한다. 장착 인자는 프레임만 옮기고, 실물의 내부 파라미터는 드라이버 `camera_info`다:
    - `camera_mount`: `custom`(기본, 위 머리 자리) 또는 `holder`.
    - `camera_pitch_deg`(holder, 기본 **45**): 광축이 수평 아래로 이루는 각. 홀더의 회전축(base x 방향, base (y −0.089, z 1.262)를 지남, Holder_1.dae 회전 원판의 볼트 원)으로 돈다. 45가 robot_v3가 내보낸 판 각도이고, 45에서는 홀더가 robot_v3 그대로 그려진다.
    - `camera_parent`(기본 `Head_1`), `camera_xyz`·`camera_rpy`(custom, 기본 = 위 머리 자리): sensor_d415 원점(케이스 아래 나사면, x 앞·y 왼쪽·z 위)을 그 링크 안 이 위치·자세에 둔다. custom이면 `camera_pitch_deg`는 쓰지 않고 홀더는 robot_v3 그대로 그려진다: 실물에 홀더가 **없으므로**(사용자 2026-11-29) robot_v3의 `Holder` 링크는 프레임만 남고 `camera_mount:=holder`일 때만 그려진다(`gen_body_xacro.py`). 시뮬레이터의 홀더 충돌 상자는 남아 있지만 큐브·책상하고만 접촉하도록 되어 있고 그 자리에 닿을 것이 없다.
  - 홀더 모델: `camera_holder_tilt` 프레임이 회전축 위에 있고, 카메라 케이스(D415 99×23×20 mm; D455는 124×26×29 mm) 뒷면이 판(66×40 mm, 축에서 63.8 mm)의 4 mm 돌기 두 개 위에 판 가운데(base x 0.005)로 앉는다(D415: 뒷면이 원점 뒤 10.0 mm, 케이스 중심이 원점 위 11.5 mm; 45°에서 돌기까지 +0.02 mm). **robot_v3에서 바꾼 것 하나**: 고정 관절 `base_link_to_holder`가 피치 − 45°만큼 회전축으로 돌아서(`gen_body_xacro.py`, 메시는 그대로) RViz에서도 카메라가 판 위에 앉아 보인다. 홀더 메시는 한 덩어리라 스탠드에 물린 클램프까지 같이 돈다(실물은 팔과 판만 돈다). 그래서 45°보다 숙이면 그려진 클램프가 스탠드 가로대 아래쪽에 파고들어 보인다(55–75°에서 19–40 mm, 그림만의 문제; 45°와 35°는 0). 케이스와 홀더 나머지·스탠드·늘어뜨린 팔 사이는 모든 피치에서 31 mm 이상 떨어져 있다(메시 표본 ~1 mm 해상도).
  - 움직이는 부모: `camera_parent`가 관절로 움직이는 링크면 TF(robot_state_publisher)는 따라가지만, 시뮬레이터와 `camera_coverage.py`는 카메라를 세계에 고정해 두므로 거부한다(`jax_sim.camera.model_frames`). vision_node는 지금 TF를 **최신 값**(`Time()`)으로 읽는다. 머리처럼 움직이는 곳에 달면 영상 stamp 시점의 TF를 읽도록 바꿔야 한다.
  - 영상(시뮬레이터, `jax_sim.camera`): 컬러 848×480, fx = fy = **616.9**(D415 컬러 수평 화각 69°; 실물은 `camera_info` 값을 쓴다). 정렬 뎁스는 **Min-Z 0.298 m**(D415 최대 해상도 1280×720에서 약 45 cm를 848 px로 비례)보다 가까우면 0, 뎁스 화각 **65°×40°** 밖이면 0(좌우 약 31 px, 위아래 약 16 px 띠; 컬러 광축 기준이며, 뎁스 원점이 컬러에서 15 mm 떨어져 거리에 따라 띠가 옮겨 가는 것은 모델에 없다), 3 m보다 멀면 0. 숫자 출처: RealSense "D401, D415, D430, D457 GMSL" 비교표(realsenseai.com, 2026-04): D415 뎁스 FOV 65°×40°(±3°), RGB FOV 69°×42°, RGB **롤링 셔터** 1920×1080, Min-Z 약 45 cm, 적정 거리 0.5–3 m, 뎁스 최대 1280×720, **IMU 없음**. 기준선 55 mm와 케이스 치수·렌즈 위치는 realsense2_description `_d415.urdf.xacro`(infra2 −0.055 m, 컬러 +0.015 m, 99×23×20.05 mm). Intel D400 데이터시트 PDF는 이 환경에서 받지 못했다(mouser·intel·arrow 차단/시간 초과) → 실물의 `camera_info`와 데이터시트로 다시 확인할 것.
  - 시뮬레이터의 홀더 충돌 메시는 브래킷 전체를 감싼 상자(10×11×26 cm)라 그리지 않는 geom 그룹(3)에 넣었다(접촉은 그대로). 시뮬레이터도 홀더를 모델과 같이 돌린다. 실물 홀더와 스탠드는 렌즈 앞의 큐브 칸을 가리지 않는다(`scripts/camera_coverage.py`가 매번 확인).
  - **보이는 범위**(아래 숫자는 2026-11-28 **임시 자리**의 기록; 머리 자리는 이 항목 뒤)(`scripts/camera_coverage.py`: `/sim/reset` 무작위 큐브가 나오는 reach 칸 164개 × yaw 7개(−45…45°, 15° 간격)를 시뮬레이터로 그리고 실제 검출기를 돌림; 큐브가 어떤 yaw에서도 화면에 걸칠 수 없으면 그리지 않고 "outside the image"): **기본값(목 위 머리, 55°)에서 158/164칸이 yaw 7개 모두**, **164칸 전부가 어떤 yaw에서는** 검출된다(마커 33–41 px, 거리 0.59–0.68 m, 최대 오차 2.12 mm / 0.42°). 빠지는 6칸은 모두 화면 안에서 한 각도(yaw 0 또는 −15°)만 ArUco 디코딩이 빠진다: 40 mm 마커 둘레 흰 여백이 5 mm(한 칸 6.7 mm보다 좁음)라 비스듬히 보면 먼 쪽 여백이 1–2 px로 줄어 검은 테두리가 배경과 붙는다(→ TODO #12: 여백 ≥ 한 칸 권장). D415는 화각(69°)이 D455(90°)보다 좁아 스탠드 가운데에서는 오른쪽 칸들이 화면 밖이다. 찾은 자세(2026-11-28): 홀더 기하 피치 45–80° × 올림 0–0.24 m: 최고 130칸(65°, +0.24 m); base y ±0.15 m 옮김: 최고 143칸(60°, +0.24 m, 뒤로 0.15 m); 옆으로(base x −0.20/−0.25 m, 어깨 쪽): 최고 154칸; 목 위 머리(회전점 = 어깨 하우징 꼭대기, 목 25°, 0.09 m): 수평 아래 25°("머리 앞을 보는 카메라") **0칸**(큐브 윗면이 모두 화면 아래), 35° 0칸, 45° 84칸, 50° 151칸, **55° 158칸**, 60° 156칸, 65°("목을 따라 내려다보는 카메라") 144칸, 75° 131칸. 곧 (a) 머리 앞을 보는 카메라라면 30° 더 숙여야(55°) 모든 칸이 보인다. 자세한 표·그림: `_coord/coverage_d415/REPORT.md`. Min-Z는 걸리지 않는다. 그려진 홀더와 스탠드는 큐브 칸을 가리지 않는다.
  - **머리 자리의 보이는 범위**(2026-11-29, 같은 도구; `_coord/coverage_head/head65`): **머리를 그리기 전 110/164칸, 그린 뒤 107/164칸이 yaw 7개 모두**(차이 3칸은 머리 **그림자**가 가장 가까운 줄(dx +0.01)에 드리운 것; 시야를 가리는 픽셀은 0 %, 실물 조명에 따라 달라짐), 121칸이 어떤 yaw에서는 보인다(마커 36–43 px, 거리 0.57–0.72 m, 최대 오차 1.75 mm / 0.54°). 놓치는 칸은 대부분 **doc y 0.37 m 이상**(화면 밖)이다: 카메라가 몸통 가운데에 있고 정면(base −y)을 봐서 팔 쪽 영역이 화면 밖으로 나간다. 머리를 **팔 쪽으로 돌리면**(목을 세로축으로, 피치 65° 유지): 10° 138칸, 15° 148칸, 20° 148칸(163 어떤 yaw), **25° 154칸(164 어떤 yaw)**, 30° 153칸; 피치 60°에 25°면 159칸. **실물 목은 돌지 않는다**(사용자 2026-11-29). 따라서 위의 회전 숫자는 참고 기록이고, 쓰는 범위는 그대로 110/107칸이다: 시연 큐브는 doc y ≤ 0.35 m에 둔다.
  - **D455 기록**(2026-11-27, 바꾸기 전): fx = fy 424(수평 90°), 뎁스 87°×58°, Min-Z 0.345 m(1280×720 52 cm), 케이스 124×26×29 mm. 임시 자리는 홀더 기하 피치 65° + 0.16 m(xyz (0.005, −0.1059648, 1.343737), rpy (0, 65°, −90°))로 164/164칸, 홀더 45°에서 107칸. 같은 자리에서 D415는 110칸만 본다.
  - 보정 도구(아루코·체커보드)는 위치가 정해진 뒤에 만든다.
- **책상 높이(어깨축 → 책상 윗면)를 받는다**(사용자 2026-11-29, 전의 "받지 않는다"를 바꿈): 페이지 입력 → `Init.table_d_m`(카메라와 ±1 cm 검사)과 `Grasp.table_d_m`(0 = 47.25 cm). 체인과 모델은 **늘 47.25 cm인 것처럼** 돌고 `jax_policy.table_shift.ShiftedChain`이 손을 그 차이만큼 올리거나 내린다(방향 유지, 팔 7관절 IK). 범위 42.25~51.25 cm, 팔이 안 닿는 칸은 시작 전에 거부. 시뮬 164칸 × yaw 3(성공/시도): 42.25 → 489/492, 45.25 → 487/492, 47.25 → 486/492, 48.25 → 466/483(거부 9), 49.25 → 390/402(90), 50.25 → 286/291(201), 51.25 → 164/165(327). 카메라 잡기는 큐브 높이가 입력과 15 mm 넘게 다르면 거부(카메라가 본 높이를 알려 줌). 실물 미시험. 시뮬 책상: `sim_node -p table_d_m:=0.4775`.
- (전 규칙) 계산에는 사양값 47.25 cm를 쓰고, init_service가 카메라로 재서 ±1 cm 밖이면 init을 거부한다(§5.4, TODO #5).

### 5.4 `init_service` [요구]

> 구현: 계획 3(`src/jax_robot/init_service.py`), 시뮬레이터 위 통합 시험 완료(2026-11-27). **실물 미시험.**
> - **다시 init하면:** 모터마다 can_node 상태(`/can/status`의 `ak45_<id>`, 비상정지 중이면 `ak45_<id>_hold`)를 본다. `None`(arm 뒤 피드백이 끊긴 적 없음)이면 이전 프리셋을 그대로 쓰고, `NotArmed`/`NeedsRearm`(처음이거나 재부팅됨, 비상정지 중 재부팅 포함)이면 그 모터만 새로 잰다. `NoFeedback`/`MotorError`/`OverTemp`면 거부. 팔이 늘어진 자세가 아닐 때 다시 재면 0°가 틀어지기 때문이다.
> - `None`인데 init_service가 그 프리셋을 모르면(init_service만 다시 켜짐) 거부한다: 지금 자세가 로봇 0°라는 보장이 없다. 비상정지 후 모터 전원을 껐다 켜거나 can_node를 다시 켠다.
> - **2026-11-30부터, 팔이 늘어져 있으면 4개를 새로 잰다:** 버티고 있으면(모두 5° 이내) 다른 검사를 다 통과한 뒤 `/can/release`로 놓고, 멈추면 잰다. 이미 `Released`면 0° 근처(10°, 3번 20°)일 때 잰다. 하나라도 멀면 모두 유지한다(팔이 들렸거나 어디에 걸림). 정한 영점은 `/init/ak45_preset_deg`(latched)로 나가고, 보정 때보다 0.3° 넘게 다르면 robot_service가 보정을 버린다.
> - 다시 init해도 정지 창(3단계)은 반드시 통과해야 한다. `/init`은 한 번에 하나만 돌고, 도는 중에 온 호출은 "init already running"으로 거부한다.
> - 정지 창 1.0 s: 위치 범위 < 0.2°, |ERPM| < 100. 책상 높이: 뎁스 점을 `base_link`로 옮겨 가장 넓은 수평면의 z(5 mm 히스토그램 최빈값 중앙값) → 어깨축(1.2125)까지 거리, 47.25 ± 1.0 cm 밖이면 거부. `skip_table_check`로 건너뛸 수 있다.
> - 8단계(vision_node 확인)는 계획 6에서 붙인다.
> - **쉬는 동안의 구독(2026-11-27):** 쉬는 동안에는 `/can/status`(2 Hz)와 `/tf_static`(래치, 처음부터 받아 두어 `/init` 때 카메라 위치를 안다)만 구독한다. AK45 피드백(50 Hz)과 명령 결과(robot_service가 돌 때 180 Hz)는 `/init`이 도는 동안, 카메라 뎁스·camera_info(30 Hz)와 `/tf`(joint_state_merger가 있으면 30 Hz)는 책상 높이를 재는 동안에만 구독한다. `/tf_static`까지 `/init` 때 새로 구독했더니, 부하가 큰 호스트에서 갓 띄운 스택의 첫 `/init`이 2 s 안에 카메라 TF를 못 받아 실패했다. 전에는 이것을 늘 MultiThreadedExecutor로 받느라 쉬는 동안 CPU 22–46 %(vcan 시뮬, 호스트 부하에 따라; dds-udp 보고 50–60 %)를 썼고, 지금은 0.4–8 %(대개 1–3 %). 카메라 영상이 약 절반, 나머지는 파이썬 실행기로 받는 AK45 피드백과 TF였다. 피드백 구독이 새로 생기므로 정지 창(1.0 s)은 첫 피드백이 온 뒤부터 잰다(1 s 안에 안 오면 전과 같이 "too few feedback samples"). 책상 높이 계산은 그대로다.

서비스 `/init` (`jax_interfaces/srv/Init`, 응답: 성공 여부, 모터별 프리셋, 실패 이유).

1. `can_node`가 살아 있고 버스 상태가 정상인지 확인한다.
2. AK45 4개의 피드백이 모두 들어오는지, 에러가 0인지, 온도가 상한 아래인지 확인한다.
3. 모터가 멈춰 있는지 확인한다(속도 ≈ 0, 일정 시간 동안 위치 변화 < 0.2°).
4. 피드백 N개를 평균해 프리셋을 정한다 → `ak45_node/set_preset`. 해상도는 0.1°다.
5. 서보 프리셋을 설정 파일에서 읽는다 → `finger_node`, `servo_node`의 `set_preset`.
6. `/can/arm`을 부른다. **첫 AK45 명령은 현재 위치(로봇 0°)**라서 팔이 움직이지 않는다.
7. 서보를 시작 자세로 보낸다. 서보는 현재 위치를 몰라서 첫 명령에 한 번에 점프한다. 사람이 지켜보는 상태에서 한다.
8. `vision_node`가 큐브를 보고 있는지 확인한다(선택).
9. 카메라 뎁스로 책상 평면을 재서 어깨축 기준 높이를 구한다. 47.25 ± 1 cm(모델 학습 범위) 밖이면 init을 거부한다(계산에는 사양값을 쓰고, 이 값은 검사에만 쓴다).

- 전제: init을 부를 때 팔은 **늘어뜨린 자세(모델의 모든 관절 0°)**에 있어야 한다. 모델 체인이 이 자세에서 시작한다.

### 5.5 `robot_service` [요구 + 세부 제안]

> 체인 계산 구현: 계획 4(`src/jax_policy`, ROS 없음), 2026-11-27. **실물 미시험.**
> - `Chain(tables, kin, policy, cube_pos, cube_yaw_deg).step(StepInput) -> StepOutput`: 한 번 = 60 Hz 한 스텝, 시간은 스텝 수 × 1/60 s. 출력은 14관절 목표각(Isaac 순서, rad, 문서 부호). 단계 `raise → settle(8.65 s 고정) → push(75스텝 = 60스텝 이동 1.0 s + 15스텝 유지) → grasp → return → done`, 실패 `failed`. grasp는 9.9 s에 시작한다.
> - 큐브는 문서 월드 좌표로 받는다(`cube_pos`, 시작 때 yaw 1회). 놓는 범위(`reach_mask_v65`) 밖이면 생성할 때 거부한다.
> - 쥐기 시작부터 10 s 안에 큐브가 4 cm 이상 0.5 s 들리지 않으면 `failed`("no lift"), 복귀 시작부터 5 s 안에 완료 조건이 안 되면(복귀 중 떨어뜨림) `failed`. 입력·정책 출력에 NaN이 있으면 `ChainError`.
> - **사전 파지를 README보다 0.5 cm 더 낮춘다**(1.0 cm, 2026-11-27 사용자 결정, `raise_path.PREGRASP_LOWER_M`). README 규칙(0.5 cm)에서는 맨 위 손가락 1이 큐브 윗면보다 약 3 cm 위에 있어 손가락 2 + 엄지로만 쥐었다. MuJoCo 15번 비교: 0.5 cm 성공 15/15, 손가락 1이 거의 안 닿은 경우 3/15; 1.0 cm 성공 15/15, 손가락 1 모두 닿음(손가락–책상 접촉력 2.2 → 4.1 N); 1.5 cm는 가장자리 칸에서 실패. README 하한 −1 cm는 그대로다.
> - 모터로 보내는 목표는 관절마다 1 rad/s 넘게 바뀌지 않는다(README 5.3 학습 모터의 속도 한계, 안전을 위해 유지). 관측에는 제한 전 목표를 넣는다(학습과 같음).
> - **밀어 넣기를 1.0 s(60스텝)로 늘린다**(2026-11-27 사용자 결정, `chain.PUSH_MOVE`). README 7.3은 30스텝(0.5 s)이다. 그 속도로는 reach 칸 164개 중 38개에서 관절이 1 rad/s보다 빨라야 한다(가장자리·구석 칸 1.1–1.89 rad/s, 기준 칸 0.64). 위 1 rad/s 제한과 AK45 자체 속도 한계가 빠른 관절(팔꿈치, 어깨 yaw, 아래팔 roll)만 늦추고, 손 경로가 휘어 손가락이 쥐기 전에 큐브를 2–3 cm 밀고 돌린다. 그 뒤 정책이 모서리를 집고 접점이 미끄러져 큐브를 놓친다("no lift", "cube lost during the return"). 60스텝이면 모든 칸 중심에서 0.95 rad/s 이하다(칸 면적의 1.3 %, 구석 한 곳은 아직 최대 1.73 rad/s). 근거(`scripts/cell_map.py`, `_coord/cellmap/ANALYSIS.md`, 모터 속도 한계와 실측 타이밍을 넣은 지도, 칸 164개 × yaw −30/0/+30 × 3회 = 1476회):
>   - 30스텝 97.1 % → 60스텝 98.3 %(같은 시드 짝비교: 31회 고침, 13회 깨짐, 부호 검정 p = 0.01). 아래 접촉 모델까지 넣으면 98.6 %.
>   - 라이브 약한 칸 doc (−0.415, 0.17) yaw 15: ROS 스택에서 30스텝 1/9 → 60스텝 4/4, 기준 칸은 그대로 성공. 밀린 거리 29 mm → 8 mm(`test_chain_mujoco`).
>   - 대가: 잡기 한 번이 0.5 s 길어진다.
> - 시뮬레이터(jax_sim)는 MuJoCo no-slip을 켠다(`noslip_iterations = 10`, 2026-11-27 사용자 승인). 끄면 접촉이 하중에 밀려 큐브가 손에서 미끄러진다. 켠 상태에서 체인이 큐브 4곳 모두 완료, 15.3–16.0 cm 들어 올림(README 14.3–16.0 cm).
> - **시뮬레이터의 손가락–큐브 접촉은 비틀림 마찰을 가진다**(condim 4, torsion 0.005 m, μ 2.0 그대로; 2026-11-27 사용자 결정, `WorldParams.finger_cube_condim/_torsion`). 다른 접촉 쌍은 condim 3 그대로다.
>   - 실물 큐브는 고무로 싸여 있고 12 mm FSR 패드에 눌리므로 접촉은 점이 아니라 면이다. condim 3 점 접촉은 비틀림을 전혀 버티지 못해(마찰 벡터의 0.005는 무시됨) 모서리를 집은 손가락이 큐브 면을 따라 미끄러지기 쉽다.
>   - MuJoCo의 비틀림 계수는 길이다(최대 비틀림 토크 = 계수 × 법선력). 반지름 R인 균일 원형 접촉면은 (2/3)·μ·R·F_n을 버틴다. μ 2.0, R ≈ 4 mm(패드 반지름 6 mm 안)이면 0.005 m다. 0.010 m는 7.5 mm 면이라 패드보다 커서 보수적인 0.005를 골랐다.
>   - 결과: 약한 칸 5곳 비교에서 condim 3 18/45, condim 4 34/45, μ 2.5 17/45(미끄럼 마찰을 올려도 소용없음). 지도 전체에서는 97.1 → 97.6 %로 차이가 작다(왼쪽 가장자리는 좋아지고 오른쪽 가장자리 일부는 나빠짐, p = 0.34). 그래서 고침이 아니라 실물에 더 가까운 모델로서 택했다. 60스텝 밀어 넣기와 함께 98.6 %.
> - **직접 시험(`test_chain_mujoco`)은 AK45가 목표를 1 rad/s 이하로 따라가게 한다**(sim_node의 `Ak45Emulator`, 실물 모터와 같음). 목표를 바로 넣으면 결과가 낙관적이다(지도 99.3 % vs 97.1 %). ROS 명령 기록을 MuJoCo에 다시 넣어 보면 이 속도 한계가 있어야만 ROS 결과가 재현된다. 라이브 약한 칸(−0.415, 0.17, yaw 15)을 시험에 넣었다. 30스텝이면 큐브가 쥐기 전에 21–29 mm 밀려 실패하고, 60스텝은 통과한다.
> - 큐브를 못 보는 스텝(`cube_pos=None`)은 마지막 위치를 유지하고 속도 0, 연속 스텝 수를 `missing_steps`로 낸다. 몇 스텝에서 멈출지는 robot_service(계획 5)가 정한다(TODO #9).
> - 숫자 확인: README 7.1 매듭값·7.3 Δ·8.1 θ와 관측 예시(0.01°/1e-6 안), 넘겨주기 기록 4개 순운동학(2 mm 안), ONNX ↔ TorchScript 기준 출력(5e-4 안).

> 노드 구현: 계획 5(`src/jax_robot/robot_service.py`, 판단 로직 `grasp_logic.py`), 시뮬레이터 위 통합 시험(2026-11-27). **실물 미시험.**
> - **인터페이스:** 액션 `/robot/grasp`(`Grasp`: `cube_source` = `vision` | `sim_truth` | `manual`, manual만 `dx_m`, `dy_m`, `yaw_deg` 사용). 피드백 10 Hz(`stage`, `t`, `missing_steps`). 결과 `stage` = `done` | `failed`(체인 판정) | `canceled` | `aborted`(시작 조건·중단 조건), `done`이면 `handover_state_json`. 한 번에 목표 하나(실행 중 온 목표는 거절). `/robot/cube_marker`(`visualization_msgs/Marker`, `base_link`, 50 mm 상자): 체인이 쓰는 큐브 위치.
> - **루프:** 60 Hz 타이머가 `Chain.step()` 한 번 → 14관절 목표를 `/ak45/command`(4), `/finger/command`(6), `/servo/command`(4)로 매 스텝 셋 다 보낸다. 체인 시간은 스텝 수라 타이머가 늦으면 움직임만 느려진다. 좌표: `CubeState`(`base_link`) → 문서 좌표 `p_doc = Rz(−π/2)·p_base + (0, 0.01, −0.005)`; `/sim/truth/cube`는 문서 좌표 그대로. yaw는 ±45°로 접는다.
> - **송신 확인:** 명령마다 `/{dev}/command_result`가 `accepted=True`이고 `sent_id`가 그 장치의 id 전부(ak45 1–4, finger 0–5, servo 6–9)여야 한다. 아니거나 0.5 s 안에 결과가 없으면 중단.
> - **큐브 출처:** `vision` — 새 `valid` 프레임은 그 스탬프와 함께, 새 프레임이 없으면 마지막 `valid` 프레임을 원래 스탬프 그대로 다시 넣고, 가장 최근 프레임이 `valid=false`이거나 마지막 `valid` 프레임이 0.5 s보다 오래되면 "못 봄"(`None`). **손에 가려진 동안 메우기**(2026-11-27 사용자 승인, 라이브 시연에서 잡고 드는 동안 마커가 3.5–7 s 가려져 정책이 책상 위 위치를 보고 큐브를 놓침): 손이 쥔 상태(README 7.8: 엄지 + 손가락 1·2 중 하나 ≥ 0.3 N)에서 본 `valid` 프레임마다 `오프셋 = 측정 큐브 − 손끝 중점(보낸 목표 순운동학)`을 잡고, 못 보는 동안 쥐고 있으면 `손끝 중점 + 오프셋`을 측정으로 넣는다(스탬프 = 마지막 프레임 스탬프 + 그 뒤 체인 시간, `missing_steps`는 늘지 않음). 새 `valid` 프레임이 오면 늘 그것을 쓴다. 쥐지 않았거나 오프셋이 없으면 `None`. **쥐기 전에 가려진 경우**(2026-11-27 보완, 코디네이터 결정: 카메라를 거치대에 둔 시연에서 닫히는 손가락이 쥠 0.12 s 전에 마커를 가려 쥔 채 본 프레임이 없었고, 오프셋을 못 잡아 rise 0 → vision 잡기 9번 중 8번 "no lift"; 같은 칸 sim_truth는 2/2): 오프셋이 없을 때 **쥠이 생기는 스텝**에서 `오프셋 = 마지막 valid 프레임 − 그 스텝의 손끝 중점`을 잡는다(큐브는 쥠이 들어 올리기 전까지 마지막으로 본 자리에 있고, 그 뒤 손가락이 그 위로 닫혔다). 세 조건을 모두 만족해야 한다: (a) 카메라가 살아 있음(`valid` 여부와 관계없이 최신 메시지가 0.5 s 이내), (b) 카메라가 도는 중에 마커가 사라짐(그 `valid` 프레임 뒤 0.5 s 안에 `valid=false` 프레임이 옴), (c) 그 프레임이 1.5 s 이내(`GRIP_LATCH_MAX_AGE_S`). 1.5 s의 근거: MuJoCo에서 쥠은 grasp 시작 0.65–0.75 s 뒤에 생기고 압력이 10 Hz라 robot_service는 최대 0.1 s 늦게 본다. 그래서 grasp 시작에 마커가 가려지면 robot_service가 쥠을 보는 시점은 0.6–0.85 s 뒤이고, 1.5 s는 그 약 2배다. 마커가 사라지고 한참 뒤에 생긴 쥠(큐브가 밀려나거나 옮겨진 경우)은 먼 위치를 물려받지 않는다. 조건이 맞지 않으면 `None`이다. 쥠이 생기는 스텝에서만 잡고, 쥔 채 이어지는 스텝에서는 다시 시도하지 않는다(그 사이 손이 큐브를 이미 들었을 수 있다). 스탬프는 기준 프레임부터 센 체인 시간이다. 쥠은 처음 생긴 뒤 0.13 s 안에 1–3스텝 끊겼다가(4칸 중 3칸) 완료까지 유지되며, 끊긴 스텝은 `None`이다. `sim_truth` — `/sim/truth/cube` 최신값(시뮬레이터 전용). `manual` — 기준 (−0.285, 0.26) + (dx, dy), z 0.760; 엄지와 손가락 1·2 중 하나가 0.3 N 이상(README 7.8의 쥠 조건, 손가락 1은 가볍게 닿는 일이 잦다) 된 첫 스텝에 `오프셋 = 큐브 − 손끝 중점(보낸 목표 순운동학)`을 잡고 그 뒤로는 손끝 중점 + 오프셋(손에 붙어 움직인다고 가정, 임시, 카메라 없을 때의 대안, [TODO](TODO.md) #13). manual 스탬프는 체인 시간.
> - **시작 조건**(어기면 아무것도 보내지 않고 `aborted`): `/can/status` 수신·OK/WARN·`armed=true`·`estop=false`; 0.5 s 이내의 `/ak45/state`; 14관절(AK45 측정, 서보 마지막 보낸 값)이 모두 0에서 3° 이내(늘어뜨린 자세 — 완료 뒤 다시 잡으려면 팔을 늘어뜨리고 `/init`부터); 1.2 s 이내의 `/finger/pressure`(§9 #18); 큐브(`vision`: 0.5 s 이내 `valid`, `sim_truth`: 0.5 s 이내 메시지, `manual`·전부: `reach_mask_v65` 안).
> - **중단 조건**(그 틱부터 더 보내지 않음 → can_node가 마지막 AK45 목표를 재송신, 서보는 마지막 PWM 유지 = 그 자리 유지): 취소 → `canceled`; `/can/status` ERROR·`estop`·`armed≠true`, 명령 거부·결과 없음(0.5 s), AK45 추종 |측정 − 보낸 목표| > 10°가 0.5 s, 압력 1.2 s 넘게 없음(§9 #18), `ChainError`, raise·settle·push 단계에서 큐브 못 봄 120스텝(2 s) 초과 → `aborted`. grasp·return에서는 가림이 정상이라 체인 자체 시한(10 s / 5 s)에 맡긴다(TODO #9).
> - **사용자 결정(2026-11-27):** ① AK45 송신 누락 허용: `/ak45/command_result`에서 id가 "id N: tx dropped (resend will retry)"로 빠진 경우(can_node가 목표를 저장하고 10 Hz로 재송신)는 모터마다 **연속 3틱까지** 넘기고 4틱째에 중단("ak45 N: tx dropped 4 ticks in a row"). 다른 이유로 빠진 AK45 id, 빠진 손가락·서보 id(재송신 없음)는 바로 중단. ② 추종 감시로 중단할 때만 `/ak45/state`의 **측정 각도로 `/ak45/command` 한 번**을 보내 AK45를 그 자리에 세운 뒤 멈춘다(같은 잠금 안에서 보내 이것이 마지막 명령). 다른 중단(취소, 비상정지, 거부 …)은 마지막 목표 유지 그대로.
> - **최종 리뷰 수정(2026-11-27):** 결과 콜백이 끝낸 뒤 틱이 한 번 더 보내지 않도록 송신은 실행 잠금 안에서 결과 여부를 확인; 한 번에 하나 잠금은 execute에서 잡음(ACCEPT 뒤 execute가 안 불려도 새지 않음); `/vision/cube`의 `frame_id`가 `base_link`가 아니면 `valid=false`로 봄; 시작할 때 `/can/status`가 1.5 s 이내이고 `ak45_1`–`ak45_4`가 모두 `None`이어야 함; 종료(Ctrl-C) 때 실행 중인 목표를 "shutting down"으로 끝냄.
> - **실행기(2026-11-27):** 모든 콜백을 rclpy `EventsExecutor`(스레드 하나)로 돌린다. execute 콜백은 async로 실행 종료(`finish()`가 완료하는 Future)를 기다리고, 시작 때 `/can/status` 대기(2 s)도 1회용 타이머로 기다린다. 어디서도 블록하면 안 된다. 전에는 `MultiThreadedExecutor(6)`가 시간 대부분을 파이썬 대기 집합 재구성과 스레드 사이 넘김에 써서, 부하가 있으면 60 Hz 틱이 11–19 Hz(체인 시간/실제 시간 0.20–0.31)로 떨어졌다 → 잡기 시간 초과, 장치 끊김 감지 0.642 s(틱 안에서 검사), 실물 동작 3–5배 느림. vcan 시뮬 sim_truth 잡기 측정(반 코어 = robot_service와 바쁜 루프를 CPU 하나에 고정):
>
>   | 실행기 (async execute) | 반 코어: 체인/실제, `/ak45/command` | 제한 없음: 체인/실제, CPU | 쉴 때 CPU |
>   |---|---|---|---|
>   | MultiThreaded(6) | 0.67–0.68, 40–41 Hz, 추종 중단 | 0.963–0.992, 93–97 % | 10 % |
>   | SingleThreaded | 1.000, 60.1 Hz (CPU 37–41 %) | 1.000, 65–66 % | 7 % |
>   | **Events** | **1.000, 60.1 Hz (CPU 26–28 %)** | **1.000, 47–49 %** | **1 %** |
>
>   실행기만으로 반 코어에서 60 Hz를 지키므로 전용 제어 스레드는 두지 않는다(스레드를 두면 GIL을 다투고 상태 스냅샷 잠금이 늘어난다). 시험 `test_sim_truth_grasp_runs_in_real_time_on_half_a_core`: 반 코어에서 체인/실제 ≥ 0.95, raise 첫 5 s `/ak45/command` ≥ 57 Hz, `done`.
> - **정책 추론 스레드(2026-11-27, 코디네이터 승인):** jax_policy `OnnxPolicy`는 onnxruntime을 스레드 하나(intra/inter op 1)로 돌린다. 기본값(코어 수만큼의 스레드 풀)은 추론마다 뒤에서 바쁘게 기다려 60 Hz에서 코어 하나를 썼다(103 % → 1.0 %, 추론 0.13 ms 그대로). robot_service CPU: 제한 없음 43–48 % → 12 %, 반 코어 26–28 % → 11 %, 60.1 Hz·체인/실제 1.000 그대로.
> - **RViz:** `joint_state_merger`가 `/ak45|finger|servo/state`를 14관절 `/joint_states`(30 Hz, 안 온 관절 0)로 합쳐 `robot_state_publisher` → TF → RViz2 RobotModel(`/robot_description`). `rviz:=true`로 `jax_bringup/rviz/jax.rviz`(Fixed Frame `base_link`, RobotModel, TF, 컬러 영상 `/camera/camera/color/image_raw`, 큐브 마커).
> - **시뮬 시험에서 본 것:** 호스트 CPU가 바쁠 때(부하 13–21/16코어) 시뮬레이터(Python)의 AK45 피드백이 0.2–1.5 s 끊겨 can_node의 200 ms 감시가 AK45를 막는다(`NoFeedback`) → `/init` 실패·잡기 중단. 안전 동작으로는 맞다. `manual` 출처는 처음 계획대로 "세 손가락 모두"에 걸었을 때 손가락 1이 0.3 N 아래에 머무는 동안 실제 큐브가 이미 들려 추정이 약 3 cm 늦었고 정책이 큐브를 놓쳤다(1/3 성공) → 쥠 조건을 README 7.8로 바꾼 뒤 5/5.

- 인터페이스: `/robot/grasp` **액션**(`jax_interfaces/action/Grasp`). **[요구: 액션, 2026-11-26]**
  - 체인이 약 15초 걸리므로 진행 단계를 피드백으로 보내고 중간 취소를 받는다.
  - 취소하면 마지막 목표를 유지하고 멈춘다.
- 입력:
  - `/ak45/state`, `/finger/state`, `/servo/state`
  - `/finger/pressure`
  - `/vision/cube`
  - `/can/status`
- 출력: `/ak45/command`, `/finger/command`, `/servo/command`

#### 워크플로우 [요구]

> 명령이 오면 모델에 현재 로봇 상태를 보낸다 → 나온 값을 로봇에 반영한다 → 반영에 성공하면 현재 상태를 다시 모델에 보낸다 → 완료까지 반복한다.

모델 사양에 맞춘 세부 사항 **[제안]**:
- **주기는 60 Hz로 고정한다**(모델 학습 dt = 1/60 s).
- **"반영 성공" = 명령이 검증을 통과해 `can_node`에서 송신된 것.** 모터가 목표에 도달할 때까지 기다리지 않는다.
  - 모델은 **보낸 목표각**을 관절 상태로 받도록 학습했다(모델 README 8.1, 13.15). 엔코더 값을 넣으면 학습과 달라진다.
  - 거부나 송신 실패가 나면 그 스텝에서 체인을 멈춘다.
- **"모델"은 신경망 하나 + 스크립트 체인이다.** 신경망은 닫기·들기 단계에만 쓴다. 단계마다 목표각을 만드는 쪽만 바뀌고, 루프는 하나다.

| 단계 | 시간 | 목표각을 만드는 쪽 | 다음 단계 조건 |
|---|---|---|---|
| 0 대기 | — | — | Grasp 명령 + 큐브 측정(위치, 각도 1회 확정) + 범위 검사(`reach_mask`) |
| 1 들어올리기 | 0–8.0 s | 경로 P_geo + 조회표 S(dx, dy) | 시간 |
| 2 대기 | 8.0–8.65 s | 마지막 목표 유지 | 8.65 s 고정 |
| 3 밀어 넣기 | 1.25 s (1.0 s 이동 + 0.25 s 유지; README 7.3은 0.5 s 이동) | q_h + smoothstep·Δ | 시간 |
| 4 닫기 + 들기 | 약 2–6 s | **신경망 grasp_lift_25550** + 닫기 힘 제어 + 들기 IK | 큐브가 4 cm 이상 들린 상태 0.5 s |
| 5 ㄴ자 복귀 | 2.5 s | q0 → q_L 보간, a7 = +1 고정 | 시간 |
| 6 완료 판정 | ≥ 0.5 s | q_L 유지 | 모델 README 7.8 조건 0.5 s → 성공 + `handover_state` 반환 |

- **매 스텝 (60 Hz):**
  1. 상태 모으기
  2. 관측 45개 만들기
  3. 정책 실행
  4. 닫기 / IK / 복귀
  5. 관절 한계로 자르기
  6. 명령 발행(송신 확인)
  7. 보낸 목표각을 다음 관측용으로 저장
- **중단 조건:**
  - 취소
  - `can_node` 버스 이상
  - 모터 차단(피드백 끊김·에러·온도)
  - AK45 측정 각도와 보낸 목표가 X° 넘게 차이 남(추종 감시, v1 `watch.py`)
  - 큐브를 N 스텝 넘게 놓침
  - 중단하면 마지막 목표를 유지한다.

#### 모델 실행 구성 [제안]
- 모델 코드는 ROS를 쓰지 않는 순수 Python 패키지 `jax_policy`로 분리한다. 실물 없이 시험할 수 있다(v1 방식).
  - onnxruntime으로 `grasp_lift_25550.onnx`을 실행한다.
  - 조회표 `.pt` 4개는 한 번 `.npz`로 바꿔 두어 런타임에 torch가 필요 없게 한다.
  - `robot_v3` URDF와 pinocchio로 손끝 중점과 6×6 야코비안을 계산한다(들기 IK, 관측 34–36).
- **URDF [요구: 원본 레포에서 가져옴, 2026-11-26]:** `models/robot_v3/`
  - JaxIsaacLab `artifacts/deploy_2026-11-05/robot_v3`(커밋 `f0a0e7e`)를 수정 없이 복사했다. 출처는 `models/robot_v3/SOURCE.md`에 있다.
  - 쓰는 파일은 과제용 `urdf/JAXV3_Assembly.urdf`(URDF_1109, 모델 부호 규약)다. 원본 `JAXV3_Assembly_1109_original.urdf`는 참고용이다.
  - `team-jax/URDF` 레포(2026-09-09, Humanoid 베타)는 옛 로봇이라 쓰지 않는다.
  - 확인(Jazzy 컨테이너):
    - `check_urdf` 파싱에 성공했고, pinocchio로 관절 14개를 읽었다.
    - 모델 README 7.8의 넘겨주기 자세를 순운동학으로 계산했다. 손(MG996R)이 문서 좌표 (−0.2636, 0.2956, 0.9448) m, 어깨축 아래 0.2627 m로 나와 README 값 (−0.264, 0.296, 0.945), 0.263 m와 일치한다.
- 단위 시험: 시뮬 기록(`handover_state_*_example.json`, 모델 README의 예시 값)으로 경로·조회표·Δ 값이 문서와 같은지 숫자로 비교한다.

---

### 5.6 `web_node` — 웹 관제 화면 [요구 2026-11-28 + 설계]

> 설계 `docs/superpowers/specs/2026-11-28-web-dashboard-design.md`(사용자 승인 2026-11-28, 시안 v3), 계획 8. 패키지 `src/jax_web`(ament_python), compose 서비스 `web`(SETUP §7).

- rclpy(`SingleThreadedExecutor`, 데몬 스레드) + aiohttp(주 asyncio 루프). `0.0.0.0:8080`, 로그인 없음(연구실 LAN 전용), 인터넷 없이 돈다: three.js 0.160.0과 urdf-loader 0.12.3을 `jax_web/static/vendor/`에 넣었다(라이선스·출처 `SOURCE.md`).
- HTTP: `GET /`(화면), `/static/*`, `/robot.urdf`(`jax_description` xacro, 인자는 `JAX_XACRO_ARGS` 또는 파라미터 `xacro_args`, `"k:=v k2:=v2"`), `/meshes/<pkg>/<path>`(그 패키지 share 안의 메시·텍스처만, `.dae`는 gzip), `/scene.json`(jax_sim 책상, base_link), `/video.mjpg`(컬러 영상을 비율 유지로 640×360 안에, ≤ 15 fps; 카메라가 없으면 회색 화면), `/ws`(웹소켓: 상태 15 Hz `{"type": "state", ...}`, 명령, 응답 `{"type": "reply", "cmd", "ok", "message"}`).
- 받는 것: `/can/status`, `/sim/status`(2 s 안에 받으면 SIM, 아니면 REAL), `/ak45/state`, `/finger/pressure`(쥐기 판정은 robot_service와 같은 `gripped`), `/vision/cube`(문서 좌표로 바꿔 보임), `/joint_states`(3D), `/robot/cube_marker`, 컬러 `camera_info`(시야, 카메라 살아 있음), TF base_link ← camera_info의 frame_id(2 Hz), 액션 피드백·결과. 컬러 영상은 `/video.mjpg`를 보는 브라우저가 있을 때만 구독한다. 카메라 모델 이름에는 기대지 않는다.
- 명령 허용 목록(그 밖은 `not allowed`):

  | 명령 | 하는 일 | 조건 |
  |---|---|---|
  | `stop` | `/can/estop` | 언제나. 다른 명령 뒤에 줄 서지 않는다 |
  | `reset` | `/sim/reset {random_cube: true, seed: -1}` | SIM만, 잡기 중 아님 |
  | `init` | `/init {skip_table_check: false}` | 잡기 중 아님 |
  | `grasp` | `/robot/grasp`: `vision` / `sim_truth`(SIM만) / `manual`(dx, dy ±0.3 m, yaw ±45°) | 한 번에 하나: 통과시키는 순간 예약하므로 두 번 누름·두 브라우저도 두 번째는 `grasp already running` |
  | `cancel` | 진행 중인 목표 취소 | 잡기 중 |

- 규칙:
  - stop 말고는 하나씩 처리한다. 서비스·액션 서버가 없으면 2.5 s 안에 `ok=false`와 이유를 답한다. 있으면 `/init` 30 s, `/sim/reset` 10 s, `/can/estop` 3 s까지 답을 기다린다.
  - 잡기를 보낸 브라우저(탭마다 sessionStorage의 id)의 웹소켓이 닫히거나 1.5 s ping에 0.75 s 안에 pong이 없으면 끊긴 것이다. 2.0 s 안에 다시 붙지 않으면 목표를 취소한다(팔은 그 자리, §5.5).
  - 웹은 관찰과 명령 전달만 한다. 웹이 죽어도 스택은 돈다. 웹 STOP은 편의 기능이고, 비상정지의 최종 수단은 실물 스위치와 `can_node`다. 콜백 하나가 예외를 던져도 ROS 쪽은 계속 돈다(로그만).
  - DDS: 카메라 영상을 받으므로 SHM 프로필(`docker/fastdds_shm.xml`, §7.1). compose `web`은 `network_mode: host`, `ipc: host`, `docker/entrypoint.sh`.
- 부하(시뮬 스택, 2026-11-28): 브라우저가 없을 때 코어 하나의 약 12 %(초당 약 180개 메시지의 파이썬 콜백), 영상을 보는 브라우저 하나에 약 22 %.
- **제어 화면** (2026-11-29, 헤더의 관제/제어 전환): 실물 첫 시험에서 쓰던 기능을 웹에 넣었다.
  - 명령 추가: `can_up`(can0 1 Mbit/s·txqueuelen 1000으로 올림: `sudo -n` → `pkexec`, 안 되면 칠 명령을 답; 손으로 올려 txqueuelen이 짧은(기본 10) can0은 txqueuelen만 1000으로), `stack_start`/`stack_stop`/`stack_restart`(`ros2 launch jax_bringup robot.launch.py camera:=<페이지의 '카메라 포함', 기본 stack_camera>`를 새 프로세스 그룹으로; 끄기는 launch에 SIGINT → SIGTERM(launch가 노드마다 한 번씩 넘김; 그룹 전체에도 보내면 노드가 두 번 받아 robot_service가 종료 중 abort, 2026-11-29) → 그룹에 SIGKILL; 터미널에서 띄운 스택(`external`)도 끄기·다시 켜기로 같은 식으로 끔(Ctrl-C처럼); 상태에 launch 노드 10개 각각의 실행 여부와 camera:=false 여부; 로그·pid는 `$ROS_HOME/jax_web/`; 다른 곳에서 띄운 스택은 `external`로 보이고 두 번 띄우지 않음; 스택이 켜져 있는데 `can_node`·`init_service`·`robot_service` 중 없는 것은 `missing`으로 보임(launch는 노드 하나가 죽어도 계속 돎: can0이 꺼진 채 띄우면 can_node만 바로 죽음, 2026-11-29); web_node가 꺼져도 스택은 그대로; 파라미터 `manage_stack`), 수동 잡기 오프셋은 페이지가 먼저 묻는다: `GET /reach.json`(reach_mask_v65 지도), `GET /reachable?dx=&dy=`(robot_service와 같은 `Tables.reachable`; 범위 밖이면 잡기를 보내지 않음, 2026-11-29). `init`은 선택 `skip_table`(카메라 장착 위치가 아직 없어 `table not seen`일 때 책상 높이 확인 없이; 페이지 체크박스, 기본 확인함), `joint`(관절 하나, 로봇 각도 °: `joints.yaml`의 실효 한계 밖은 거부·자르지 않음 → `/ak45|finger|servo/command`; 장치 노드·can_node가 다시 검사, Init 전에는 can_node가 막음). 잡기 중에는 `joint`·`stack_*`·`can_up`을 거부, stop은 언제나.
  - 받는 것 추가: `/can/ak45/feedback`(온도·전류·명령 가능), `/finger/state`·`/servo/state`, `/can/pressure_raw`, `/{ak45,finger,servo,can}/command_result`(최근 8개). HTTP `GET /joints.json`(관절 표). 1 s마다 can0 링크와 스택 상태(`jax_web.stack`).
  - 화면: 연결(can0·스택·로그), 준비(Init, AK45 표), 모터 수동 제어(14관절 슬라이더 + 보내기, 확인창), 압력(바이트·N, 0x48 이상 초록), 명령 결과.

## 6. 인터페이스 패키지 `jax_interfaces`

구현됨(계획 1): `src/jax_interfaces/msg/`

```
msg/MotorCommand.msg     header, uint8[] id, float64[] angle_deg          (모터 기준 °, header.stamp가 명령 식별자)
msg/CommandResult.msg    header(명령의 것), string target, bool accepted, uint8[] sent_id, string reason
msg/Ak45Feedback.msg     header, uint8[] id, float64[] position_deg, speed_erpm, current_a, int8[] temperature_c,
                         uint8[] error, float64[] age_s, bool[] commandable
msg/PressureRaw.msg      header, uint8[] data                              (0x006 그대로)
```

계획 2–6에서 정의 [제안]:

```
msg/Pressure.msg         header, float32[6] adc01, float32[6] force_n     (finger_node가 발행)
msg/CubeState.msg        header(base_link), geometry_msgs/Point position, float64 yaw_deg(±45 접음), bool valid, float32 confidence   [정의됨]
srv/Init.srv             --- bool success, string message, float64[] ak45_preset_deg
srv/SetPreset.srv        float64[] preset_deg (비면 현재 값 측정) --- bool success, string message
action/Grasp.action      string cube_source(vision|sim_truth|manual), float64 dx_m, dy_m, yaw_deg --- bool success, string stage, string message, string handover_state_json --- string stage, float32 t, int32 missing_steps   [정의됨]
```

## 7. 실행 환경 (도커) [요구: ROS 2 Jazzy 컨테이너 / 세부 제안]

- 기반 이미지: `ros:jazzy-ros-base` (받음, 2026-11-26)
- 추가 패키지: `can-utils`, `ros-jazzy-pinocchio`, `ros-jazzy-diagnostic-updater`, RealSense(`ros-jazzy-librealsense2`, `ros-jazzy-realsense2-camera`), pip `onnxruntime`
- 실행 옵션:
  - `--network host`: 호스트의 `can0`이 보이고, ROS DDS도 같은 네트워크로 쓴다.
  - RealSense: compose `robot` 서비스(dev + 호스트 `/dev` 바인드 + `device_cgroup_rules` `c 81:* rmw`, `c 189:* rmw`). ROS apt의 librealsense2 2.59는 커널 V4L2 백엔드라 `/dev/video*`(81)와 `/dev/bus/usb`(189)가 둘 다 필요하다. 바인드라서 나중에 꽂거나 리셋으로 다시 잡힌 장치도 보인다. 드라이버는 `robot.launch.py`·`camera.launch.py`의 `realsense2_camera_node`(`jax_bringup.camera`, SETUP §11).
  - `can0` 설정(`ip link set can0 up type can bitrate 1000000`)은 **호스트**에서 한다. 컨테이너에 NET_ADMIN을 주지 않는다.
- 레포 구성:

```
docker/Dockerfile
scripts/docker.sh        build | dev(호스트 네트워크) | test(자체 네트워크 + NET_ADMIN, vcan0)
scripts/build.sh, scripts/test.sh   컨테이너 안에서 colcon build / test (산출물은 볼륨 jax_build:/build)
src/jax_interfaces/      msg·srv·action (ament_cmake)
src/jax_can/             can_node (C++)
src/jax_devices/         ak45_node, finger_node, servo_node (Python)
src/jax_vision/          vision_node (Python)
src/jax_robot/           init_service, robot_service (Python), launch
src/jax_policy/          모델·조회표·순운동학 (ROS 없는 Python)
src/jax_common/          관절 표 config/joints.yaml(번호·부호·한계·서보 zero), 압력 모델 (ROS 없는 Python)
models/deploy/           grasp_lift_25550.onnx, 조회표 *.npz (JaxIsaacLab에서 변환, SOURCE.md)
models/robot_v3/         URDF_1109 + 메시 (JaxIsaacLab에서 복사, 가져옴)
models/robot_v4/         목·머리 URDF + 메시 (2026-11-29, 팔은 쓰지 않음; SOURCE.md)
docs/ARCHITECTURE.md
```

- 시험: `scripts/docker.sh test scripts/test.sh` — 테스트 컨테이너의 자체 네트워크에 `vcan0`를 만들어 시험한다(호스트 네트워크는 건드리지 않음). v1처럼 가짜 AK45(피드백 50 Hz)를 쓴다.
- `docker/compose.yaml`(compose v2): `docker compose -f docker/compose.yaml run --rm test scripts/test.sh`(시험, 헤드리스), `... run --rm dev bash`(스택), `... up sim`(MuJoCo 시뮬레이터 + 뷰어 창, 호스트 vcan0), `... up web`(웹 관제 화면 `:8080`, §5.6). 시뮬레이터 사용법은 `docs/superpowers/specs/2026-11-26-mujoco-sim-design.md` §6.
- 런치: `ros2 launch jax_bringup sim.launch.py`(vcan0, 시뮬레이터용) / `robot.launch.py`(can0, 실물). compose가 없는 PC에서는 `scripts/docker.sh`로 같은 일을 한다.
  - 두 런치 모두 can_node, 장치 노드 3개, robot_state_publisher, `init_service`, `robot_service`, `joint_state_merger`를 띄운다. `rviz:=true`면 RViz2도(dev 컨테이너, X11: 호스트에서 `xhost +local:docker`).
  - 잡기 한 번(시뮬레이터, 팔이 늘어진 상태에서):
    ```
    ros2 launch jax_bringup sim.launch.py rviz:=true
    ros2 service call /init jax_interfaces/srv/Init '{skip_table_check: false}'
    ros2 action send_goal --feedback /robot/grasp jax_interfaces/action/Grasp '{cube_source: sim_truth}'
    ```
    카메라로 잡으려면 `cube_source: vision`(vision_node 필요), 카메라 없이 기준 위치에 놓았으면 `'{cube_source: manual, dx_m: 0.0, dy_m: 0.0, yaw_deg: 0.0}'`. 취소는 `send_goal` 창에서 Ctrl-C. 다시 잡으려면 팔을 늘어뜨리고(`/sim/reset` 또는 실물에서 사람 손) `/init`부터.
  - **시연 영상 녹화**(시뮬레이터, 헤드리스, 2026-11-27): `scripts/record_grasp_stack.sh`가 시험 컨테이너 안에서 vcan0·빌드·sim_node·`sim.launch.py`를 띄우고 `scripts/record_grasp.py record`로 칸마다 `/sim/reset` → `/init` → `/robot/grasp`(기본 `vision`)를 진짜로 돌리며 `/sim/truth/*`, 컬러 영상(JPEG), `/vision/cube`, `/robot/cube_marker`, 액션 피드백·결과를 기록한 뒤, 스택을 끄고 `render`로 영상을 만든다. 칸마다 최대 `--tries`번, 첫 성공에서 멈춘다(`--all-tries`면 전부). 실패한 시도도 `_FAILED` 클립으로 남는다.
    ```
    OUT=/home/bit/orca/workspaces/jax/_coord/videos
    JAX_BUILD_VOLUME=jax_build_dds docker compose -f docker/compose.yaml run --rm -e ROS_DOMAIN_ID=88 \
      -v "$OUT":/videos test scripts/record_grasp_stack.sh /videos/recordings /videos \
      --cell=-0.295,0.27,0 --cell=-0.375,0.43,30 --tries 3
    ```
    - 칸은 `--cell=[이름=]x,y,yaw`(문서 좌표 m, °; 음수 때문에 `=`로 붙인다). 다시 그리기만: `-e RENDER_ONLY=1`, 시점 등은 `-e RENDER_ARGS="--azimuth 240 --distance 1.2"`.
    - 결과: 시도마다 `<칸>_try<n>_success|_FAILED.webm`(VP8) · `.mp4`(H.264) · `.gif`(800 px, 3배속 미리보기), 성공 클립을 이은 `combined.webm`/`.mp4`, `README.md`(칸·결과 표). 기록(`recordings/*.pkl`, `manifest.json`)이 남아 시점만 바꿔 다시 그릴 수 있다.
    - 화면: 왼쪽 = 기록한 `/sim/truth` 상태를 오프라인으로 다시 그린 3인칭 MuJoCo 화면(URDF의 시각 메시 .dae, 시뮬레이터는 충돌 메시로 그림; `--look sim`이면 시뮬레이터와 같은 모양), 오른쪽 = 기록한 D455 컬러 영상 + ArUco 검출·`/vision/cube`·체인이 쓰는 큐브, 아래 = 단계·체인 시간·실제 큐브 높이·결과. 오프라인으로 그리는 이유: 녹화가 시뮬레이터에 GPU 일을 더하지 않고(구독 몇 개뿐), 30 fps 시간축이 고르고, 로봇을 다시 돌리지 않고 시점을 바꿀 수 있다.
    - 시험 컨테이너에서 sim_node의 `/sim/truth/*`는 10–11 Hz, 컬러 영상은 19–22 Hz로 왔다(한 실행기에서 카메라 렌더링과 함께 돌아 명목 30 Hz보다 느림). 왼쪽 화면은 진실 상태를 3차 Hermite 보간한다.

### 7.1 DDS 전송 (Fast DDS 2.14) [결정 2026-11-27]

- **기본은 UDPv4만 쓴다**(`docker/fastdds_udp.xml`, compose의 `FASTRTPS_DEFAULT_PROFILES_FILE`, dev·test 컨테이너).
- **공유 메모리(SHM)는 카메라 영상 길에만 쓴다**(`docker/fastdds_shm.xml`, 16 MB 세그먼트): 영상을 내는 쪽(sim 컨테이너의 sim_node, 실물에서는 `robot.launch.py`·`camera.launch.py`의 RealSense 드라이버)과 받는 쪽(vision_node, `camera_check`). vision_node는 `jax_vision/launch/vision.launch.py`가, RealSense 드라이버는 `robot.launch.py`가 `JAX_SHM_PROFILES_FILE`(compose가 넣음)을 `additional_env`로 준다. 두 프로필을 가진 참가자끼리는 1.2 MB 영상을 SHM으로 주고받고, 나머지 짝은 모두 UDP로 말한다. RViz의 영상 표시는 UDP다(바쁠 때 프레임이 빠질 수 있음, 표시만).
- 시험 컨테이너도 기본은 UDP다. 영상 시험(`jax_vision/test`)은 파일마다 SHM 프로필을 정한다.
- 이유(데모 2026-11-27, 호스트 네트워크 + ipc host):
  - 새 참가자가 들어올 때(join storm) `can_node`가 DDS 안에서 330–400 ms 멈췄다. 그동안 `/can/ak45/feedback`(타이머)과 `/can/pressure_raw`가 함께 끊겼고, 커널 CAN 기록에서는 버스가 멀쩡했다. 무장 중이면 NoFeedback → NeedsRearm이 된다(잡기 거부 "AK45 1-4 NeedsRearm"). 같은 때 ak45_node도 `__rmw_publish → … → RTPSWriter::send_nts → pthread_mutex_lock`에서 400 ms 멈췄다(py-spy).
  - 원인(Fast DDS 2.14.7 소스): 쓰기마다 참가자 전체 송신 뮤텍스(`RTPSParticipantImpl::sendSync`의 `m_send_resources_mutex_`, 이 빌드는 시간 제한 없음)를 잡는다. SHM 전송은 다른 참가자의 포트를 처음 열 때 `Port::healthy_check()`를 하는데, 그 포트의 대기 중인 리스너가 방금 감시 스레드에게 확인된 상태면 `port_wait_timeout = 1000/3 = 333 ms`를 잔다. 그동안 그 프로세스의 모든 쓰기가 멈춘다.
  - 저장소 storm(8회 × 짧게 사는 rclpy 노드 4개, 2.5 s 간격) 결과: SHM+UDP 프로필 `/can/ak45/feedback` 최대 간격 346·329 ms, `/can/pressure_raw` 399 ms → UDP만 38·38 ms, 압력은 보통의 10 Hz 간격. 잡기 9번씩도 같은 모양.
  - 시험 컨테이너 안(자체 네트워크·/dev/shm): storm만 돌리면 SHM으로도 멈추지 않았다(최대 21–29 ms, 9가지 변형, can_node에 333 ms 잠 없음). finger_node와 명령(4 Hz)을 함께 돌리면 옛 기본값에서 `/can/ak45/feedback` 간격 348 ms, `/can/pressure_raw` 지연 249 ms, 명령→결과 299 ms였다. 재현이 타이밍에 달렸으므로 수신 스레드 시험은 고장을 주입한다(아래).
  - `test_grasp_vcan.py`(시험 컨테이너, 13개, 3번씩): 옛 기본값(fce144d)에서 3·5·5개 실패, 거의 모두 "finger pressure stale 0.54–1.62 s"(DDS 멈춤). 바꾼 뒤 5·0·5개 실패, 멈춤 증상은 없고 "no result"(40 s 안에 체인이 끝나지 않음) 9개와 노드 강제 종료 후 abort 0.64 s > 0.6 s 1개. "no result"는 robot_service의 60 Hz 틱이 실제로 12–19 Hz로 돈 것이다(체인 시간/벽시계 0.2–0.3). py-spy: 표본의 65–69 %가 rclpy MultiThreadedExecutor의 wait set 재구성, `_tick`은 7 %. 같은 컨테이너에서 SHM으로 돌려도 0.29로 같았다(UDP 0.31) → 전송과 무관한 robot_service 문제.
- **컨테이너 시작 때 `fastdds shm clean`**(dev·sim은 `docker/entrypoint.sh`, 시험은 `scripts/test.sh`): 죽은 컨테이너가 남긴 SHM 파일 때문에 새 참가자가 `SharedMemTransport::OpenInputChannel`에서 영원히 멈췄다(init_service가 `Node.__init__`를 못 넘음). 이 명령은 주인이 없는 파일만 지운다.
- **`can_node`의 수신 스레드는 발행하지 않는다**: 0x006 압력 프레임은 받은 시각을 붙여 큐(`HandoffQueue`, 50개, 넘치면 가장 오래된 것을 버리고 `/can/status`의 `pressure_dropped`로 셈)에 넣고, 별도 스레드가 `/can/pressure_raw`로 낸다. DDS 쓰기가 멈춰도 AK45 피드백 처리(`Ak45Guard::on_feedback`)는 계속된다.
- 시험:
  - `jax_can/test/test_can_node_dds_stall.py`: can_node 송신을 LD_PRELOAD로 1 s마다 0.4 s 붙잡아도 무장 중 `/can/status`에 NoFeedback/NeedsRearm이 없고 압력 프레임이 하나도 빠지지 않는다.
  - `jax_bringup/test/test_dds_profiles.py`: 프로필·compose·런치·정리 설정.
  - `jax_bringup/test/test_dds_storm_guard.py`: 기본 프로필에서 storm(8회 × 4개) 중 can_node 출력 간격·지연 < 100 ms, finger_node 명령→결과 < 100 ms. 옛 기본값에서는 위 348/249/299 ms로 실패했다(재현은 타이밍에 달림).

## 8. 안전 규칙 요약

1. CAN 소켓은 `can_node` 하나만 연다.
2. init(프리셋 + arm) 전에는 AK45 위치 명령을 보내지 않는다.
3. 범위 밖 명령은 자르지 않고 거부한다. 로봇 각도는 장치 노드가, 모터 각도는 `can_node`가 검사한다.
4. 피드백 끊김, 에러 코드, 과열인 모터에는 명령을 보내지 않는다.
5. 체인 중 이상이 생기면 마지막 목표를 유지하고 멈춘다.
6. 실물 첫 시험은 작은 각도(2°)로 방향과 축을 확인한 뒤 한다.

## 9. 결정 기록 (2026-11-26/27, 사용자 답)

| # | 항목 | 결정 |
|---|---|---|
| 1 | 서보 6–9 대응 | v1 표 그대로 (§4.1) |
| 2 | AK45 1–4 대응 | v1 표 그대로 (§4.2). 부호는 실물 확인 전 |
| 3 | 종료·비상정지 | 마지막 위치 유지. Brake 0A는 쓰지 않음 (§5.1) |
| 4 | 잡기 명령 | ROS 2 액션 `/robot/grasp` (§5.5) |
| 5 | 계층 분리 | 제안대로: `can_node`는 모터 각도, 장치 노드는 로봇 각도 (§2.1) |
| 6 | 구현 언어 | `can_node`만 C++, 나머지 Python |
| 7 | 모터별 회전 방향 | v1 `calibration.json` 참고 (§4.3) |
| 8 | 카메라 (2026-11-27) | Intel RealSense D455. 최종은 로봇 머리. 머리 URDF 전까지 모델 기본값은 임시 자리(`camera_mount:=custom`, 홀더 기하로 피치 65° + 0.16 m, 164/164칸). 실물 홀더(`camera_mount:=holder`)는 기울기만 조절, 기본 45° (§5.3). IMU로 기울기 잡기는 보류 |
| 8b | 카메라 (2026-11-28) | **Intel RealSense D415로 바꿈**(IMU 없음, 화각 69°). 모델 기본값은 머리 URDF 전 임시 자리: 어깨 하우징 꼭대기를 목 회전점으로, 목 25°, 0.09 m 위, 광축 수평 아래 55°(158/164칸 모든 yaw, 164칸 어떤 yaw). 8의 D455 자리는 기록으로 남김 (§5.3) |
| 9 | 사전 파지 (2026-11-27) | README 규칙보다 0.5 cm 더 낮춘 1.0 cm(`raise_path.PREGRASP_LOWER_M`): 손가락 1이 큐브에 닿게 (§5.5) |
| 10 | 압력 프레임 형식 (2026-11-27) | STM32 펌웨어 그대로: 표준 0x006, 6바이트, 100 ms, byte k = 센서 k+1의 12비트 ADC ≫ 4. 배선 순서는 미정(TODO #1, finger_node `pressure_order`) |
| 11 | 손에 가려진 큐브 (2026-11-27, 옛 TODO #9) | 쥔 동안 손끝 중점(보낸 목표 순운동학) + 오프셋으로 메움. 쥐기 직전에 가려지면 쥠이 생기는 스텝에 1.5 s 이내 마지막 프레임으로 오프셋 (§5.5 "큐브 출처") |
| 12 | DDS 전송 (2026-11-27) | UDPv4 기본, 공유 메모리는 카메라 영상 길(영상 내는 쪽 + vision_node)만. 컨테이너 시작 때 `fastdds shm clean` (§7.1) |
| 13 | 밀어 넣기 (2026-11-27) | 60스텝 = 1.0 s(`chain.PUSH_MOVE`, README 30스텝). 모터 목표 1 rad/s 제한은 그대로 (§5.5) |
| 14 | 시뮬 접촉 (2026-11-27) | MuJoCo `noslip_iterations = 10`, 손가락–큐브 condim 4 · torsion 0.005 m · μ 2.0(고무 큐브의 면 접촉) (§5.5) |
| 15 | AK45 2 회전 방향 (2026-11-28) | `joints.yaml` AK45_2 `sign: -1`. 팀에서 "2번 모터가 실물과 반대"라고 전함(사용자 2026-11-28), 모델 README 5.1(원본 URDF_1109 대비 Isaac 1 = 어깨 롤만 부호 반대)과도 맞는다. 장치 노드와 시뮬레이터가 같은 표를 쓰므로 시뮬 동작은 그대로다. 나머지 모터와 함께 실물에서 확인(HANDOFF A3, TODO #6) |
| 16 | 서보 0~5 실물 배선 (2026-11-28) | 0 가운데 첫, 1 옆 첫, 2 엄지 첫, 3 가운데 끝, 4 옆 끝, 5 엄지 끝(`joints.yaml`, §4.1). 압력 0x006 바이트 0 가운데, 1 옆, 2 엄지, 3~5 미연결. Finger_1 = 가운데는 가정 |
| 17 | AK45 온도 상한 (2026-11-28, 사용자) | 60 → **100 °C**: can_node `max_temperature_c` 기본값(넘으면 그 모터 잠금, 재시작까지)과 init_service `MAX_TEMP_C`(넘으면 /init 거부). 사용자 결정 — v1 대시보드는 75 °C 에서 힘을 뺐고 이 모터는 113 °C 기록이 있다. 100 °C 근처까지는 보호가 없으니 온도를 보며 쓴다 |
| 18 | 압력 시간 제한 (2026-11-28, 사용자) | robot_service `PRESSURE_STALE_S` 0.5 → **1.2 s**: 실물 버스 에러로 STM32 가 0x006 을 0.5~0.7 s 끊음(10 s 에 69/100개, 최대 700 ms, can0 error-passive 1323번) → 잡기가 raise 4 s 에 중단됨. 펌웨어 재전송 대기 최대 1 s 보다 크게. 버스 에러 자체(샘플 포인트 75% → 87.5%, 종단)는 따로 고친다. **2026-11-29(사용자):** 늦으면 끊지 않고 기다린다: 0.5 s 넘으면 보내기와 체인을 멈추고 다음 프레임부터 이어서, 10 s 넘으면 중단. 실물 간격 0.1/0.3/0.7/1.5/2.5…8.5 s = 실패마다 0.2→0.4→0.8→1.0 s 기다리는 펌웨어(레포 54bacfd와 다름), 버스 에러 29/29개가 STM 프레임 자리, AK45는 손실 0 |

정해지지 않은 것은 [`docs/TODO.md`](TODO.md)로 분리했다.
