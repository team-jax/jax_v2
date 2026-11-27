# MuJoCo 시뮬레이터 설계 (실물 대신 쓰는 가짜 로봇)

> 작성 2026-11-26. 상태: 설계 승인 대기. 빌더 확인(리뷰어) 반영: RotationBody 영점, 큐브·책상 겉모습.
> 관련 문서:
> - `docs/ARCHITECTURE.md`: 노드 구성, CAN 프로토콜 §4, 안전 규칙 §8
> - `docs/TODO.md`
> - 모델 레포: JaxIsaacLab `artifacts/deploy_2026-11-05/`의 `README.md`, `MUJOCO_SIM2SIM.md`, `CAMERA.md`. 이 문서에서는 "모델 README", "SIM2SIM 문서"라고 부른다.

## 1. 왜 만드나

- 지금은 실물 로봇이 없다.
- 사용자는 **init부터 robot_service까지의 전체 워크플로우**를 실물 없이 검증하고, **눈으로 보고** 싶어 한다.
  - 워크플로우: 프리셋 → arm → 잡기 명령 → 들어올리기 → 쥐기 → 들기 → ㄴ자 복귀 → 완료
- 큐브 위치는 실물처럼 **인텔 RealSense 카메라 영상**에서 와야 한다. 그래서 카메라도 시뮬레이션한다.

## 2. 목표 / 비목표 / 반목표

**목표**
1. 우리 스택(can_node, ak45/finger/servo_node, init_service, robot_service, vision_node)을 **한 줄도 바꾸지 않고** 시뮬레이터에 붙여 돌린다.
   - 실물로 갈 때 바뀌는 것은 두 가지뿐이다: CAN 인터페이스 이름(`vcan0` → `can0`)과 카메라 출처(시뮬 → `realsense2_camera` 드라이버).
2. 시뮬레이터는 실물 하드웨어처럼 행동한다.
   - vcan0 위에서 AK45 4대와 STM32 보드와 **같은 CAN 프레임**을 주고받는다.
   - RealSense 드라이버와 **같은 토픽**으로 컬러·뎁스 영상을 낸다.
3. 사용자가 **MuJoCo 뷰어 창**으로 팔과 큐브를, `rqt_image_view`로 카메라 영상을 실시간으로 본다.
4. AK45의 "전원을 켠 위치 = 0°"를 흉내 낸다. 그래서 init(프리셋)이 실제로 의미 있게 시험된다.
5. 쥐기가 물리로 일어난다: 접촉, 압력 센서, 모터 힘 한계.

**비목표**
- 정책 성공률을 Isaac 수준으로 재현하기. SIM2SIM 검증은 이 프로젝트의 일이 아니다.
- 보정값 검증. 모터 부호·영점·관절↔모터 대응이 맞는지는 실물에서 확인한다(TODO #6–8). 시뮬레이터는 우리 스택과 **같은 설정 파일**을 읽으므로, 설정이 틀려도 시뮬레이터에서는 맞아 보인다.
- 실물 서보의 반응 속도·백래시, 카메라 잡음·지연 모델링(나중 확장).
- Isaac Sim, Gazebo.

**반목표** (기술적으로 돌아가도 이러면 실패)
- 시뮬레이터 때문에 우리 스택 코드에 `if sim:` 분기가 생기는 것.
- 시뮬레이터가 CAN·카메라를 거치지 않고 정답(큐브 위치, 관절값)을 스택에 몰래 주는 것.
  - 정답 값은 **검증용 토픽(`/sim/truth/*`)**으로만 내고, 우리 스택은 이 토픽을 구독하지 않는다.
- 정책이 성공하도록 사양 값(마찰, 힘 한계, 배치)을 몰래 바꾸는 것. 값은 SIM2SIM 문서를 따르고, 바꾸면 이 문서에 이유를 적는다.

## 3. 접근 방식 (사용자가 A 선택, 2026-11-26)

| | 방식 | 판단 |
|---|---|---|
| **A** | **MuJoCo 시뮬레이터를 vcan0 뒤에 두고, 카메라는 RealSense 토픽 흉내** | **선택.** 스택을 바꾸지 않고 init–완료 전체를 검증하는 유일한 방법이다. SIM2SIM 문서가 MuJoCo 모델 사양(힘 한계, 마찰, 서보 흉내)을 이미 정해 두었고, CPU만으로 돈다 |
| B | Gazebo | CAN·압력은 어차피 직접 만들어야 한다. 약한 손가락으로 작은 큐브를 쥐는 접촉이 불안정하고, 이 모델로 검증된 적이 없다 |
| C | Isaac Sim | 모델을 학습한 시뮬레이터라 가장 정확하다. 하지만 NVIDIA RTX가 필요한데 이 PC는 NVIDIA 드라이버가 동작하지 않는다(2026-11-26 `nvidia-smi` 실패) |
| — | 물리 없는 운동학 흉내 + RViz | 쥐기와 완료 판정(압력, 큐브 높이)을 검증할 수 없어 뺐다 |

사전 확인(2026-11-26, `jax:jazzy` 컨테이너, pip `mujoco`):
- `robot_v3/urdf/JAXV3_Assembly.urdf`를 MuJoCo가 읽음: 관절 14개, 충돌 STL 16개.
- 물리 1200스텝 0.01 s.
- EGL 오프스크린 640×480 렌더링 약 200 fps(CPU).
- 시각 메시 `.dae`는 MuJoCo가 읽지 못한다.

## 4. 구성

```
┌──────────────────────────── jax_sim (컨테이너 sim) ─────────────────────────────┐
│  MuJoCo 세계: URDF_1109 로봇 + 책상 + 50 mm 큐브 + 카메라            물리 500 Hz   │
│  ├ Ak45Emulator ×4  : 0x401~0x404 받음 → 위치 서보, 0x2901~0x2904를 50 Hz로 보냄    │
│  ├ StmEmulator      : 0x005 받음 → 서보 10개, 압력 6개 → 0x006을 100 ms마다         │
│  ├ CameraEmulator   : RealSense 토픽(컬러·정렬 뎁스·camera_info) 30 Hz              │
│  ├ /sim/truth/*     : 정답(큐브 자세, 관절값, 접촉력) — 검증·로그용                 │
│  ├ /sim/reset       : 로봇 전원 껐다 켜기 + 큐브 다시 놓기                          │
│  └ MuJoCo 뷰어 창 (선택, X11)                                                       │
└──────────────┬──────────────────────────────────┬────────────────────────────────┘
          vcan0 (CAN 프레임)                    ROS 토픽 (/camera/camera/...)
┌──────────────┴──────────────────────────────────┴────────────────────────────────┐
│  우리 스택 (수정 없음): can_node → ak45/finger/servo_node → init_service, robot_service │
│                         vision_node                                                │
└──────────────────────────────────────────────────────────────────────────────────┘
```

- 시뮬레이터는 ROS 노드 하나(`jax_sim/sim_node`, Python)다.
  - 물리 스텝, CAN 송수신, 렌더링을 한 프로세스에서 하고 **벽시계 기준 실시간**으로 돈다. 우리 스택이 벽시계로 돌기 때문이다(`use_sim_time`은 쓰지 않는다).
  - 실시간을 못 따라가면 경고를 내고 `/sim/status`에 실시간 배율을 낸다.
- vcan0는 호스트 또는 컨테이너 네트워크 네임스페이스에 하나만 만든다. 시뮬레이터와 스택이 같은 vcan0를 써야 하므로 둘은 **같은 네트워크 네임스페이스**에서 돈다(§8).

## 5. 시뮬레이터가 흉내 내는 것

### 5.1 세계 (SIM2SIM 문서 0절의 값을 그대로)

| 항목 | 값 |
|---|---|
| 로봇 | `models/robot_v3/urdf/JAXV3_Assembly.urdf`(과제용, 문서 부호 규약). `MjSpec`으로 읽은 뒤 액추에이터·센서·책상·큐브·카메라를 코드로 붙인다 |
| 시각 메시 | `.dae`를 빌드 때 한 번 `.obj`로 바꿔(trimesh) 시각 전용 geom으로 붙인다. 바꾸지 못하면 충돌 STL을 그대로 보여 준다 |
| 배치 | 어깨 피치축 1.2075 m, `base_link`를 z −0.005에. 책상 윗면 0.735 m. 책상 0.80 × 1.2 × 0.04 m, 중심 (−0.625, 0, 0.715). 로봇 베이스 방향은 z축 −90° (모델 README 4절, 10절) |
| 큐브 | 50 mm, 40 g. 위치는 `reach_mask_v65` 안에서 무작위, 세로축 각도는 −45°~+45° 무작위(seed 파라미터). `/sim/reset`에서 위치·각도를 지정할 수도 있다 |
| 큐브 겉모습 [사용자, 2026-11-26] | **윗면에 ArUco 마커가 있다**(그리기 켜기/끄기 파라미터. 마커를 쓸지는 계획 6에서 정함). 마커 사전·ID·크기는 미정이라 파라미터로 두고, 기본값은 `DICT_4X4_50`, ID 0, 한 변 40 mm(흰 테두리 포함 50 mm 면 가운데)로 한다 [내 결정, TODO #12]. 옆면과 몸체 색은 미정이라 중간 회색(파라미터) |
| 책상 겉모습 [사용자, 2026-11-26] | 어두운 계열(기본 짙은 회색, 무광). 파라미터 |
| 마찰 | 손가락 6링크–큐브 2.0, 큐브–책상 1.6, 손가락–책상 1.6, 손바닥·RotationBody–큐브 1.2, 나머지 로봇–책상 0.8. 접촉 쌍마다 `<pair>`로 정한다 |
| 팔 액추에이터 (Isaac 0–6, 9) | 위치 액추에이터 kp 500, kd 40. 힘 한계: 0–3 ±8, 4 ±3.92, 5 ±1.96, 6 ±0.92, 9 ±0.177 N·m. **중력 보상(구현 때 변경, 2026-11-26):** 링크 `gravcomp=1` 대신 매 스텝 **힘이 있는 관절에만** 중력 토크(`mj_rne`, 속도 0)를 `qfrc_applied`에 넣는다. 몸체 gravcomp로는 명령이 끊긴 AK45만 떨어지게 할 수 없다(SIM2SIM 0절 3번이 허용하는 방식) |
| 팔 armature (구현 때 추가, 2026-11-27) | 팔 8관절(Isaac 0–6, 9)에 armature 0.01 kg·m²(감속기를 거친 로터 관성). Isaac은 0이었지만, 0이면 자기 축 관성이 아주 작은 아래팔 롤·손 비틀기·RotationBody가 힘 한계에서 진동했다(2 ms 한 스텝에 수십 도 넘어감). 힘 없는 AK45는 감쇠 0.5 N·m·s/rad, 마찰 0.15 N·m(백드라이브) |
| 손가락 (Isaac 7, 8, 10–13) | 위치 액추에이터 kp 40, kd 2, armature 2e-4, 힘 한계 ±0.177 N·m |
| 물리 | timestep 0.002 s, **적분기 `implicitfast`**(구현 때 변경, 2026-11-26): 가벼운 링크에 kd 40을 기본(명시적 Euler) 적분기로 돌리면 kd/I·dt ≈ 8로 불안정해 ±8 N·m 사이를 진동했다. implicitfast는 액추에이터 감쇠를 암시적으로 적분한다(Isaac PD 드라이브와 같은 성질). 그 밖은 MuJoCo 기본 |

### 5.2 AK45 흉내 (`Ak45Emulator`, 모터 1–4)

- 관절 대응과 부호는 `config/joints.yaml`(§7)을 읽는다.
  - 모터 각도 = `power_on_offset + sign · q_joint`(°).
  - `power_on_offset`은 시뮬레이터를 켤 때와 `/sim/reset` 때마다 −180°~+180° 무작위(seed)로 다시 뽑는다.
  - 이렇게 해야 프리셋이 틀리면 팔이 엉뚱하게 움직이는 것이 드러난다.
- **수신** `0x40N`(확장, 4바이트): 목표 모터 각도 → 관절 목표.
  - 모터 기준 ±360°를 넘거나 길이가 틀리면 무시한다(실물 펌웨어도 거부한다고 가정).
  - 관절 목표가 URDF 한계를 넘으면 한계에서 멈춘다(물리 한계).
- **동작:**
  - 명령을 받은 모터는 위치 서보가 된다. 목표 각도로 최대 1.0 rad/s(모델 README 5.3 속도 한계)로 따라간다.
  - 명령을 **한 번도 받지 않은** 모터는 힘이 없다(kp = 0). 팔은 중력으로 늘어진 자세에 있다.
- **명령 끊김:** 마지막 명령 뒤 `hold_timeout_s`(기본 0.5 s)가 지나면 힘을 놓는다(kp = 0). 팔이 떨어지는 것이 뷰어에 보인다. 실물의 정확한 값은 모르므로 파라미터로 둔다.
- **송신** `0x290N`(확장, 8바이트) 50 Hz.
  - 위치: int16 × 0.1°, 모터 기준. 속도: ERPM = 관절 속도(rpm) × 21 × 36. 전류: 토크 / 0.1 (A, 근사). 온도 30 ℃, 에러 0.
  - 속도·전류 환산은 근사이고, 스택은 위치만 쓴다.
- **고장 주입**(서비스 `/sim/fault`): 모터 하나의 피드백 끊기, 에러 코드 넣기, 온도 올리기, 전원 껐다 켜기(새 offset). can_node의 guard와 init을 시험하는 데 쓴다.

### 5.3 STM32 흉내 (`StmEmulator`)

- **수신** `0x005`(표준, 3바이트): `[서보 id][각도×10 H][L]`. 0–1800 밖이나 id > 9면 무시한다(펌웨어와 같다).
  - 관절 목표 = `(servo_deg − zero_deg) / sign`. 값은 `config/joints.yaml`에서 읽는다.
  - 처음 명령을 받기 전에는 시뮬레이터를 켤 때의 자세(관절 0°)를 유지한다. 실물 서보도 전원이 들어오면 PWM 없이 제자리에 있다.
  - 서보는 명령을 계속 유지한다(STM이 PWM을 계속 냄).
- **압력 송신** `0x006`(표준, 6바이트) 100 ms마다.
  - 패드 6개(모델 README 6.1 순서)의 힘은 **패드 링크와 큐브 사이 접촉력**으로 구한다.
    - 손가락 1·2: 수직 성분. 엄지: 힘 크기(모델 README 6.2).
  - 힘 → RA12P 곡선 → 10 kΩ 분압 → 10비트 ADC(모델 README 6.3).
  - 바이트 배치는 **임시 규약**이다: `byte i = round(adc10_i / 1023 × 255)`. TODO #1이 정해지면 이 규약 하나만 바꾼다.
  - 이 규약은 `jax_sim`과 finger_node가 같이 쓰는 모듈 하나(§7)에만 둔다.

### 5.4 카메라 흉내 (`CameraEmulator`)

- **기종은 RealSense D435로 가정한다** [내 결정: 파라미터].
  - 컬러 **848×480(16:9), fx = fy = 615, 주점은 중앙, 왜곡 0** → 수평 약 69°, 수직 약 43°.
  - 처음 적은 "640×480, 수평 69°"는 실제 D435와 맞지 않아 구현 때 고쳤다(2026-11-26). 640×480이면 수평 약 55°다.
  - 뎁스는 컬러에 정렬한 16UC1(mm, z 거리)이고, 0.2–3.0 m 밖은 0이다.
- **토픽**은 `realsense2_camera` ROS 2 드라이버 기본값과 같은 이름·형식이다. vision_node는 실물과 시뮬을 구분하지 않는다.

| 토픽 | 형식 |
|---|---|
| `/camera/camera/color/image_raw` | `sensor_msgs/Image` rgb8 |
| `/camera/camera/color/camera_info` | `sensor_msgs/CameraInfo` (핀홀, 왜곡 0) |
| `/camera/camera/aligned_depth_to_color/image_raw` | `sensor_msgs/Image` 16UC1, mm |
| `/camera/camera/aligned_depth_to_color/camera_info` | 컬러와 같음 |

- 30 Hz, 같은 시각 stamp, `frame_id = camera_color_optical_frame`.
- **카메라 위치 [사용자: 로봇 모델(URDF)에 넣기, 대충 잡기, 2026-11-26]:** 카메라 위치는 별도 설정 파일이 아니라 **로봇 모델에 링크로** 들어간다(§7 `jax_description`). 시뮬은 그 모델에서 카메라 자리를 읽어 렌더링한다. vision_node와 RViz도 같은 모델(TF)을 쓴다.
  - 임시 위치: 장착점은 CAMERA.md 1절 그대로다(높이 1.2005 m = 어깨축 − 7 mm, 기둥 중심에서 앞으로 117.7 mm, 좌우 가운데. 문서 월드 좌표 (0, 0.1277, 1.2005)).
  - 방향은 CAMERA.md(베이스 −x 정면, 45° 아래)가 아니라 **큐브 범위 전체가 화면에 들어오게** 돌린다. 영상의 위쪽은 월드 +z 쪽이다.
  - 구현 때 실제 D435 모델(광학 원점이 장착점에서 몇 cm 떨어짐)과 큐브 꼭짓점까지 넣어 다시 구했다(2026-11-26): 피치 54.4° 아래, 요 −111.7°(`rpy = 0 0.95 −1.95`). 광축은 문서 월드 (−0.319, 0.220, 0.76)을 지나고, 범위의 모든 큐브 꼭짓점이 화면 가장자리에서 33 px 이상 안쪽에 든다. 다만 이 장착점에서는 스탠드 꼭대기 가로대(Holder)가 가까운 쪽 7/232칸(dy −0.26~−0.30)의 시선을 가린다. 가림은 방향이 아니라 장착 위치로 정해지므로, 실물 위치를 정할 때(TODO #3) 함께 본다.
  - CAMERA.md 방향 그대로면 큐브 범위가 시선에서 최대 64° 벗어나 D435 화각(좌우 ±34.5°, 상하 ±21°) 밖이다.
  - 처음 계산(범위 중심을 봄, 큐브 중심만 고려)은 가까운 모서리 큐브의 꼭짓점이 화면 아래로 16 px 벗어나서 위 값으로 바꿨다.
  - 정책은 카메라 위치를 입력으로 쓰지 않는다. 큐브 위치는 로봇 좌표로 바꿔 넣고, 학습에는 카메라 오차만 들어갔다(CAMERA.md 4절). 그래서 위치를 바꿔도 로봇 좌표 변환만 맞으면 된다.
  - 실물 위치가 정해지면 `jax_description`의 카메라 고정 관절 한 곳만 고친다(TODO #3).
- 잡음·지연·가림 모델은 넣지 않는다. 가림(손가락이 큐브를 가림)은 렌더링에서 자연히 생긴다.
- 큐브 윗면 ArUco 마커가 영상에 보이도록 텍스처로 그린다. 마커는 큐브의 위치와 세로축 각도를 직접 주므로 vision_node(계획 6) 설계에 중요하다. 다만 vision_node가 마커만 믿을지, 뎁스도 같이 쓸지는 계획 6에서 정한다.

### 5.5 검증용 정답과 제어

| 이름 | 형식 | 용도 |
|---|---|---|
| `/sim/truth/cube` | `geometry_msgs/PoseStamped` (문서 월드 좌표) | vision_node 오차 측정, 완료 판정 확인 |
| `/sim/truth/joint_states` | `sensor_msgs/JointState` (URDF 관절 이름, rad) | 프리셋·추종 확인 |
| `/sim/truth/pad_force` | `std_msgs/Float64MultiArray` 6개 (N) | 압력 경로 확인 |
| `/sim/status` | `diagnostic_msgs/DiagnosticArray` | 실시간 배율, 모터별 상태(힘 있음/없음, offset) |
| `/sim/reset` | 서비스 `jax_interfaces/srv/SimReset` (큐브 x, y, yaw, 비우면 무작위, seed) | 로봇 전원 껐다 켜기 + 큐브 다시 놓기 |
| `/sim/fault` | 서비스 `jax_interfaces/srv/SimFault` (motor id, kind, value) | §5.2 고장 주입 |

우리 스택은 `/sim/*`를 구독하지 않는다. 시험 코드와 사람만 쓴다.

## 6. 사용자가 보는 것

```
호스트 1회(재부팅마다): sudo modprobe vcan; sudo ip link add dev vcan0 type vcan; sudo ip link set up vcan0
                       xhost +local:docker
터미널 1: docker compose -f docker/compose.yaml up sim        → MuJoCo 뷰어 창(팔·책상·큐브)
터미널 2: docker compose -f docker/compose.yaml run --rm dev bash
          scripts/build.sh && source /build/install/setup.bash
          ros2 launch jax_bringup sim.launch.py                 → can_node(vcan0) + robot_state_publisher
터미널 3: (dev 컨테이너) ros2 run rqt_image_view rqt_image_view  → /camera/camera/color/image_raw
          ros2 service call /can/arm std_srvs/srv/Trigger
          ros2 topic echo /sim/status                            → ak45_<id>_offset_deg (전원 켤 때 영점)
          ros2 topic pub -r 10 /can/ak45/command jax_interfaces/msg/MotorCommand "{id: [4], angle_deg: [<offset4 + 20>]}"
          ros2 service call /sim/reset jax_interfaces/srv/SimReset "{random_cube: true, seed: -1}"
```
(구현 후 확인 2026-11-26: `up sim`에서 뷰어 경고 없이 시작, 호스트 vcan0에 0x2901–0x2904 피드백 50 Hz.)

- 뷰어에서 마우스로 큐브를 끌어 옮길 수 있다(MuJoCo 기본 기능). vision_node와 robot_service가 바뀐 위치를 따라가는지 볼 수 있다.
- 이 계획만 끝났을 때 볼 수 있는 것:
  - `/can/arm` 후 `/can/ak45/command`와 `/can/servo/command`로 팔이 움직이는 모습
  - 명령이 끊기면 팔이 떨어지는 모습
  - 카메라 영상
- init → 잡기 전체는 계획 2–6이 끝나면 같은 화면에서 본다. **이후 계획의 통합 시험은 이 시뮬레이터 위에서 한다.**

## 7. 함께 만드는 것 (시뮬레이터가 먼저 필요로 해서 앞당김)

- **`config/joints.yaml`** (원래 계획 2): 모터 번호 ↔ URDF 관절 ↔ Isaac 번호, sign, 서보 `zero_deg`, 관절 한계.
  - 값은 ARCHITECTURE §4.1–4.3(v1 표, 부호 전부 +1, 서보 영점 90°)을 따른다. 다음 예외가 있다.
  - **RotationBody(F_ROT, 서보 6) 영점 [사용자: TODO로, 2026-11-26]:** 모델 체인은 이 관절을 들어올리기 5초 동안 **0° → −170°**로 돌린다(모델 README 7.1). v1 값 90°로는 −170°가 서보 −80°가 되어 0–180 범위 밖이다.
    - 그래서 시뮬과 `config/joints.yaml`은 임시로 `zero_deg = 175`, `sign = +1`로 둔다(관절 0° ↔ 서보 175°, −170° ↔ 서보 5°). 쓸 수 있는 관절 범위는 −175~+5°이고, 모델이 쓰는 0~−170.1°를 덮는다.
    - 실물 서보가 이 170°를 실제로 도는지, 장착 방향 때문에 부호가 반대인지는 TODO #7에서 확인한다. 돌지 못하면 시작 자세와 경로를 바꿔야 하므로 그때 다시 정한다.
  - 손가락 둘째 마디(F1_2, F2_2, F3_2)는 v1 영점 90°로 관절 0–120°가 서보 90–210°가 된다. 180°를 넘는 90–120° 구간은 쓸 수 없다.
    - 모델은 0–60°만 쓴다(모델 README 7.5). 그래서 관절 한계를 0–90°로 줄여 적고, TODO #7에 기록한다.
- **압력 바이트 규약 모듈**(`jax_common/pressure.py` 또는 비슷한 이름, 빌더가 정함): RA12P 곡선, ADC 변환, 임시 바이트 규약. 시뮬레이터와 finger_node가 같이 쓴다.
- **`jax_description`** [사용자, 2026-11-26]: 로봇 모델(xacro) 하나에 다음이 들어간다.
  - `models/robot_v3/urdf/JAXV3_Assembly.urdf`(수정하지 않고 그대로 포함)
  - `realsense2_description`의 D435 모델(`camera_link`, `camera_color_optical_frame` 등 RealSense 드라이버와 같은 프레임 이름)
  - `base_link → camera_link` 고정 관절(§5.4 임시값)
  - `robot_state_publisher`로 TF를 낸다. 시뮬레이터, vision_node, RViz가 모두 이 모델 하나를 쓴다. 메시 경로를 `package://` 형식으로 바꾸는 등의 처리는 빌드 때 한다(빌더가 정함).
  - 의존 apt 패키지(Jazzy 확인): `ros-jazzy-realsense2-description`, `ros-jazzy-xacro`, `ros-jazzy-robot-state-publisher`.
- **책상 높이 [사용자, 2026-11-26]:** 사람이 넣는 파라미터로 두지 않는다.
  - 정책·조회표 계산에는 사양값 d = 47.25 cm(e = 0, dz = −0.0575)를 쓴다.
  - init_service(계획 3)가 카메라 뎁스로 책상 평면을 재고, TF로 어깨축 기준 높이로 바꿔, 47.25 ± 1 cm(학습 범위) 밖이면 init을 거부한다.
  - 시뮬 책상은 사양 높이(윗면 0.735 m)에 고정한다. 이 검사 기능은 계획 3에서 만들고, 이 계획은 시뮬 영상에 책상이 보이는지만 확인한다.
- **`jax_interfaces`**: `srv/SimReset.srv`, `srv/SimFault.srv`.
- **도커**
  - `Dockerfile`에 `mujoco`(pip), EGL/GL 런타임(`libegl1`, `libgl1`, `libglfw3`), `trimesh`, `ros-jazzy-rqt-image-view`를 넣는다.
  - `compose.yaml`에 `sim` 서비스를 추가한다.
    - X11: `/tmp/.X11-unix`와 `DISPLAY`를 넘긴다. 사용자가 호스트에서 `xhost +local:docker`를 한 번 해야 할 수 있다.
    - `dev`와 같은 네트워크 네임스페이스를 쓴다(§8).
  - compose v2 설치 전에는 `scripts/docker.sh sim`으로 같은 일을 한다.
- **`jax_bringup`** 패키지: `sim.launch.py`(지금은 can_node를 `can_interface:=vcan0`로 띄움. 이후 계획이 노드를 더함)와 `robot.launch.py`(실물, `can0`).

## 8. 네트워크와 vcan0

- 시뮬레이터와 스택은 같은 vcan0를 봐야 한다.
- **기본은 호스트 vcan0 [내 결정]**: 사용자가 호스트에서 한 번 만든다.
  ```
  sudo modprobe vcan
  sudo ip link add dev vcan0 type vcan
  sudo ip link set up vcan0
  ```
  그러면 `dev`·`sim` 컨테이너가 둘 다 `network_mode: host`로 같은 vcan0를 본다. 실물 때의 can0와 같은 구조다.
- 호스트를 건드리고 싶지 않으면 `sim` 컨테이너가 자기 네트워크에 vcan0를 만들고(NET_ADMIN), `dev`가 `network_mode: service:sim`으로 그 네트워크를 같이 쓴다.
  - 이 방식은 시험(CI)에 쓴다. `scripts/test.sh`처럼 sudo가 필요 없다.

## 9. 시험

| 시험 | 내용 |
|---|---|
| 단위 (ROS 없음) | `config/joints.yaml` ↔ 모터 각도 변환(offset 포함). AK45 프레임 → 관절 목표 → 피드백 프레임 왕복(±0.1°). 명령 끊김 뒤 힘 놓기. 압력: 0 N → 0, 1 N → 데이터시트 곡선 값, 바이트 규약 왕복 |
| 물리 | 팔 관절에 목표를 주면 2 s 안에 0.5° 이내로 선다(gravcomp + kp 500). 손가락이 0.177 N·m 넘는 힘을 내지 않는다. 책상 위 큐브가 가만히 있다 |
| 카메라 | 시뮬 카메라 자세 = `jax_description`의 `camera_color_optical_frame` TF(위치 1 mm, 각도 0.1° 안). 큐브 중심을 camera_info로 투영한 픽셀의 뎁스 = 카메라–큐브 윗면 거리(±5 mm). 큐브 범위 네 모서리가 화면 안. OpenCV `aruco`가 렌더 영상에서 마커 ID를 찾고, 마커로 구한 큐브 위치가 정답과 5 mm 안 |
| 통합 (vcan0, 헤드리스) | sim_node + can_node: arm 전 명령 → 팔 안 움직임 / arm + 현재 위치 명령 → 안 움직임 / 10° 명령 → 관절 10°(±0.5°, `/sim/truth`) / 명령 끊김 → 팔 떨어짐 / `/sim/fault` 피드백 끊김 → can_node가 해당 모터 차단 |
| 렌더 확인 | 헤드리스 EGL로 뷰어 없이 한 장 저장(`/build/sim_snapshot.png`), 사람이 본다 |

- 모든 시험은 `scripts/test.sh`(test 컨테이너, EGL 헤드리스)로 돈다. 뷰어 창은 시험하지 않는다.

## 10. 빌더에게 맡기는 것

- 다음은 빌더가 정한다.
  - `jax_sim` 내부 파일 나누기
  - MJCF 조립 코드 구조
  - `.dae` → `.obj` 변환 시점(빌드 vs 실행)
  - 렌더 스레드 구조(물리와 같은 스레드에서 30 Hz로 할지, 별도 스레드로 할지)
- 카메라 임시 위치의 정확한 값은 큐브 범위가 다 보이고 손이 큐브를 가리는 정도가 실물과 비슷하게, 빌더가 정한다.
- AK45 속도·전류 피드백 환산 상수: 스택이 쓰지 않으므로 근사면 된다.
- 실시간을 못 따라갈 때의 정책: 물리를 늦출지(배율 < 1), 렌더 주기를 줄일지는 빌더가 정한다. 어느 쪽이든 `/sim/status`에 보인다.

## 11. 남는 위험

- **임시값이 있다.** CPU 렌더링(llvmpipe) 성능은 해상도·메시 수에 따라 달라진다. 사전 확인은 충돌 메시만으로 했고, 시각 메시를 붙이면 느려질 수 있다.
- **정책 성공률이 낮을 수 있다.** MuJoCo 접촉은 Isaac(PhysX)과 다르다. 시뮬에서 쥐기가 자주 실패하면 우리 스택 버그인지 시뮬 차이인지 가려야 한다.
  - `/sim/truth`와 로그로 단계별 값(조회표 자세, 관측 45개, 행동)을 모델 README 예시값과 비교하는 것이 1차 진단이다.
- **X11 표시**: Wayland 세션(XWayland `:0`)이라 컨테이너에서 창을 띄우려면 `xhost` 설정이 필요할 수 있다. 안 되면 뷰어 없이 렌더 이미지를 토픽(`/sim/view/image_raw`)으로 내서 `rqt_image_view`로 본다.
