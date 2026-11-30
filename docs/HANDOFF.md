# HANDOFF — 지금 상태와 이어서 할 일

> 작성 2026-11-28, 기준 커밋 `c1cb4dd`(= `origin/main`). 처음이면 [`../README.md`](../README.md) → [`SETUP.md`](SETUP.md) → 이 문서 순서로 읽는다.
> 목표(사용자, 2026-11-27): **실물 로봇이 큐브를 잡는다**, 2026-11-29 무렵까지. 방법은 JaxIsaacLab front-grasp 체인 그대로, 새 학습 없음.
> 근거 보고서(`_coord/…`)는 이 개발 PC의 `/home/bit/orca/workspaces/jax/_coord/`에 있다(레포 밖). 다른 PC에서는 아래 숫자와 ARCHITECTURE의 기록이 근거다.

## 1. 지금 되는 것 (모두 시뮬레이터에서, 실물은 0회)

| 항목 | 검증한 숫자 | 근거 |
|---|---|---|
| 칸별 잡기 성공 지도 | **98.6 %** (1456/1476): reach 164칸 × yaw −30/0/+30 × 3회(이상 1 + 실측 타이밍 2), AK45 1 rad/s 추종 포함. 바꾸기 전 체인 97.1 %, 짝비교 37 고침 / 14 깨짐(p = 0.0018) | `scripts/cell_map.py`, `_coord/cellmap/ANALYSIS.md`, [`CELL_MAP.md`](CELL_MAP.md) |
| D415 임시 자리에서 보이는 칸 (2026-11-28) | **158/164칸**이 yaw 7개(−45…45°) 모두, **164칸 전부**가 어떤 yaw에서는 검출(빠진 6칸은 화면 안 한 yaw의 ArUco 디코딩 누락). 마커 33–41 px, 거리 0.59–0.68 m, 최대 오차 2.12 mm / 0.42°. 자리: 팔 어깨 하우징 꼭대기 위(실제 목 자리 아님, 아래 결정 표 참고), 광축 수평 아래 55° | `scripts/camera_coverage.py`, `_coord/coverage_d415/REPORT.md` |
| (기록) D455 임시 자리에서 보이는 칸 | **164/164칸**이 yaw 7개(−45…45°) 모두에서 검출. 마커 24–30 px, 거리 0.57–0.77 m, 최대 오차 2.19 mm / 0.90° | `scripts/camera_coverage.py`, `_coord/coverage/REPORT.md` |
| vision_node 정확도 | 시뮬 5자세 최대 1.44 mm, 0.22° (기준 ≤ 3 mm, ≤ 1.5°) | ARCHITECTURE §5.3 |
| 전체 스택으로 카메라 잡기 | **4/4 성공**(`cube_source: vision`): (−0.295, 0.27, 0°), 예전 약한 칸 (−0.415, 0.17, 15°), (−0.375, 0.43, 30°), (−0.335, 0.33, −30°). 들어 올림 14.9–15.5 cm, 체인 시간 = 실제 시간 | `_coord/videos_final/` |
| 약한 칸 (ROS 스택, sim_truth) | (−0.415, 0.17, 15°): 1/9 → **4/4**(밀어 넣기 60스텝), 기준 칸 2/2 | `_coord/cellmap/ANALYSIS.md` §6 |
| DDS 멈춤 고침 | 참가자 join storm 중 can_node 출력 최대 간격: SHM 346·329 ms(피드백), 399 ms(압력) → UDP **38 ms**. 시험 storm: 348 → 31–32 ms, 명령→결과 299 → 11–13 ms | ARCHITECTURE §7.1, `_coord/dds-udp-report.md` |
| AK45 유지 재송신 | DDS 송신을 1 s마다 0.4 s 막아도 재송신 최대 간격 0.481 s → **0.100 s**(전용 스레드) | ARCHITECTURE §5.1, `_coord/can-resend-report.md` |
| robot_service 60 Hz | 반 코어에서도 **60.1 Hz**, 체인/실제 **1.000**(전: 0.666, 추종 중단). CPU 103 % → 12 %, init_service 쉴 때 22–46 % → 0.4–8 % | ARCHITECTURE §5.5, `_coord/robot-tick-report.md` |
| 전체 시험 | `c1cb4dd`: **323/323 통과**(2026-11-28 새 클론, §1.1). 합칠 때는 321/323(간헐 2개, §6 B1) | `scripts/test.sh` |
| 웹 관제 화면 (`jax_web`) | 브라우저에서 리셋 → Init → 잡기(카메라) → done **15.0–15.1 s**, 4회(헤드리스 Chrome, 실제 마우스 클릭, compose `web` 서비스 1회 포함). 상태 15 Hz, 영상 ≤ 15 fps(시뮬 636×360), 잡던 브라우저가 사라지면 4.3 s 뒤 취소. web_node CPU(코어 하나 기준): 브라우저 없음 ≈ 12 %, 영상 1개 ≈ 22 % | `src/jax_web`(시험 53개), SETUP §7, 화면 `_coord/web/` |
| 시연 영상 | **`/home/bit/orca/workspaces/jax/_coord/videos_final/`**(4/4, `combined.webm`, 칸마다 `.webm`·`.mp4`·`.gif`, `README.md`). 예전 3/3: `_coord/videos/` | `scripts/record_grasp_stack.sh` |

### 1.1 이 문서를 쓰며 새로 확인한 것 (2026-11-28, 새 클론, 볼륨 `jax_build_handoff`, `ROS_DOMAIN_ID=91`)
SETUP을 글자 그대로 따라 했다(sudo가 필요한 단계 제외, 호스트는 이미 준비되어 있었음).
- 이미지: `docker/Dockerfile`을 캐시 없이 다시 빌드 → 성공(약 10분). `jax:jazzy`는 건드리지 않음(태그 없이 빌드).
- GPU: 컨테이너 안 `nvidia-smi -L` → `RTX 4060 Laptop GPU`, MuJoCo EGL 렌더러 → `NVIDIA GeForce RTX 4060 Laptop GPU/PCIe/SSE2`.
- 전체 시험(`scripts/test.sh`, 빈 볼륨): **`Summary: 323 tests, 0 errors, 0 failures, 0 skipped`**, 종료 코드 0, 9분 46초(빌드 포함).
- 헤드리스 시연(SETUP §8): `/init` → `ready: presets [82.6, 15.7, 156.6, 113.7] deg …, table 47.2 cm`, `vision` 잡기 → `stage: done`, 들어 올림 15.3 cm, `SUCCEEDED`, 약 1분.
- 실물 명령(로드맵 A3–A4)을 시뮬에서: AK45 1 +2° → 0°, 서보 9 +5°, `/can/servo/command` 직접 → 모두 `accepted: true`, `/can/estop` → `estop: holding last targets`.
- 시연 녹화(SETUP §10.1, 칸 (−0.295, 0.27, 0°)): 잡기 `SUCCESS`(들어 올림 15.5 cm, 체인/실제 1.00) → 녹화 프로세스가 끝에서 abort(B7, 종료 코드 134) → `-e RENDER_ONLY=1`로 다시 돌려 `.webm`·`.mp4`·`.gif`·`combined`를 얻음.
- 도구: `camera_coverage.py one` → 164/164, 2.19 mm / 0.90°(31 s, 그때 카메라는 D455; D415로 바꾼 뒤 기본값은 158/164, §1 표). `cell_map.py map --sensing ideal --limit 3` → 9/9 `done`, `report` 정상.
- **확인하지 못한 것**: sudo 단계(드라이버·toolkit 설치, vcan0 만들기, systemd 유닛 설치 — 유닛 파일은 `systemd-analyze verify` 통과)와 창으로 보는 시연(SETUP §7: 호스트 vcan0와 X를 다른 작업이 쓰고 있어서). §7의 ROS 명령 자체는 §8에서 같은 것을 돌렸다. 실물 단계(로드맵 A)는 당연히 미확인.

## 2. 한 쪽 아키텍처 (자세한 것은 [`ARCHITECTURE.md`](ARCHITECTURE.md))

```
 사용자 ── /robot/grasp (액션) ──▶ robot_service ── 60 Hz: Chain.step() → 14관절 목표(rad)
                                  │  입력: /ak45|finger|servo/state, /finger/pressure, /vision/cube, /can/status
                                  ▼
             /ak45/command   /finger/command   /servo/command      (JointState, 로봇 각도 rad)
                  │               │                 │
              ak45_node      finger_node        servo_node        프리셋·부호 → 모터 각도, 관절 한계, 결과 중계
                  │               │  ▲ /can/pressure_raw
     /can/ak45/command   /can/servo/command                      (MotorCommand, 모터 각도 °)
                  ▼               ▼
                 can_node (C++, SocketCAN 유일) ── can0 1 Mbps ── AK45 ×4, STM32(서보 10 + 압력 6)
 init_service ── /init: 피드백 확인 → 정지 창 → 프리셋 측정 → set_preset → /can/arm → 서보 시작 자세 → 책상 높이
 vision_node  ── 컬러 + 정렬 뎁스 + TF → /vision/cube (base_link)        ◀── RealSense D415 (시뮬: sim_node)
 robot_state_publisher + joint_state_merger → TF, RViz
```

| 노드 | 하는 일 | 패키지 |
|---|---|---|
| `can_node` | CAN 소켓을 여는 유일한 프로세스. 인코딩, 송신 허용 목록(0x401–0x404, 0x005), 형식·범위 검사(자르지 않고 거부), arm/비상정지, 모터 보호(피드백 200 ms 끊김·에러·과열이면 그 모터 차단), AK45 10 Hz 유지 재송신 | `jax_can` |
| `ak45_node`, `finger_node`, `servo_node` | 로봇 각도 ↔ 모터 각도(`m = p + sign·q`), 관절 한계, 명령마다 결과 하나(`/{dev}/command_result`), finger는 압력 `/finger/pressure` | `jax_devices` |
| `init_service` | `/init`. 늘어뜨린 자세에서 AK45 프리셋을 재고 arm. 다시 init 규칙(2026-11-30부터: 팔이 늘어져 있으면 4개 모두 새로 잼, 들려 있으면 재부팅한 모터만) | `jax_robot` |
| `robot_service` | `/robot/grasp`. 체인을 60 Hz로 돌리고 시작·중단 조건을 지킨다 | `jax_robot` + `jax_policy` |
| `vision_node` | ArUco(DICT_4X4_50 id 0, 40 mm) + 뎁스 → 큐브 위치·yaw, 못 보면 `valid=false` | `jax_vision` |

**안전 규칙** (ARCHITECTURE §5.1, §5.5, §8):
- **"멈춤" = 더 보내지 않음.** robot_service는 중단하면 그 틱부터 명령을 보내지 않는다. can_node가 마지막 AK45 목표를 10 Hz로 계속 재송신하고, 서보는 STM32가 마지막 PWM을 유지한다 → 팔은 그 자리에 선다. 추종 중단 때만 측정 각도로 한 번 보내 그 자리에 세운다.
- **can_node 재송신은 전용 스레드**(steady clock)라 DDS가 멈춰도 계속된다. 장치 노드나 robot_service가 죽어도 팔은 버틴다.
- **can_node가 끝나면** 재송신이 멈추고 모터가 명령 타임아웃으로 힘을 놓는다 → **팔이 떨어진다. 끄기 전에 사람이 팔을 받친다.**
- 비상정지 `/can/estop`: 새 목표를 모두 막고 마지막 AK45 목표 재송신(유지). Brake 0A(힘 풀기)는 쓰지 않는다. 풀려면 `/init`.
- init(프리셋 + arm) 전에는 AK45 위치 명령이 나가지 않는다(can_node `DISARMED`).
- 범위 밖 명령은 자르지 않고 거부: 로봇 각도는 장치 노드, 모터 각도는 can_node(AK45 ±360°, 서보 0–180°).
- 시간 제한: 명령 결과 0.5 s, 압력 0.5 s부터 기다림·10 s 중단(2026-11-29, ARCHITECTURE §9 #18), `/vision/cube` 0.5 s(못 봄), AK45 추종 |측정 − 목표| > 10°가 0.5 s, raise·settle·push에서 큐브 못 봄 120스텝(2 s), 쥐기 10 s 안에 4 cm 0.5 s 들기, 복귀 5 s. 모터 목표 변화 ≤ 1 rad/s.
- 시작 조건: armed, estop 아님, 14관절이 0에서 3° 이내(늘어뜨린 자세), 0.5 s 이내 상태·압력·큐브, 큐브가 `reach_mask_v65` 안.
- **원하는 곳에 놓기**(2026-11-30, 실물 미시험): `cube_source "place"`(dx_m, dy_m), `jax_policy/place.py`. 목표 칸의 체인 자세로 위→아래→손 폄→밀어 넣기의 반대→그 칸의 들어올리기를 거꾸로. 시뮬(무작위 칸 쌍, 책상 3가지 높이): 2 cm 안에 435/440, 오차 중간값 6 mm. 끝난 잡기(`done`)가 큐브를 쥐고 있을 때만 된다(엄지 압력이 0이면 `done`이 안 된다).
- **STOP·실패 뒤**(2026-11-29): `내리기`(`cube_source "lower"`: 올라온 길을 거꾸로, 쥔 큐브는 집은 자리에) 또는 `힘 풀기`(`/can/release`, 팔을 받치고). 스펙 `docs/superpowers/specs/2026-11-29-stop-recovery-design.md`. 실물 첫 잡기(2026-11-29, 판 위, 어깨축~판 47.9 cm): **집어 들었으나** 엄지 압력이 0이라 `no lift`로 끝남(TODO #1·#2).

## 3. 결정과 이유

모두 사용자 결정(2026-11-26/27)이고 ARCHITECTURE에 기록되어 있다. 다시 묻지 않는다.

| 결정 | 이유 | 어디 |
|---|---|---|
| **사전 파지 1.0 cm 낮춤**(README 0.5 cm) | README 규칙이면 맨 위 손가락 1이 큐브 윗면보다 약 3 cm 위라 손가락 2 + 엄지로만 쥠. MuJoCo 15번: 0.5 cm는 손가락 1이 거의 안 닿음 3/15, 1.0 cm는 모두 닿음(15/15 성공), 1.5 cm는 가장자리 칸 실패. 단 이 결정은 AK45 속도 제한 없이 검증했다(`cell_map.py --ak45-slew on`으로 다시 볼 만함) | `jax_policy.raise_path.PREGRASP_LOWER_M`, ARCH §5.5 |
| **밀어 넣기 60스텝(1.0 s)**(README 30스텝 0.5 s) | 30스텝은 가장자리·구석 칸에서 관절 1.1–1.84 rad/s가 필요. 1 rad/s 제한에 걸린 관절만 늦어져 손 경로가 휘고 큐브를 2–3 cm 밀고 돌림 → 모서리 집기 → "no lift". 60스텝: 지도 97.1 → 98.3 %, 약한 칸 1/9 → 4/4. 대가: 잡기 0.5 s 더 김 | `jax_policy.chain.PUSH_MOVE`, ARCH §5.5 |
| **모터 목표 1 rad/s 제한 유지** | README 5.3 학습 모터의 속도 한계, 안전. 관측에는 제한 전 목표를 넣는다(학습과 같음). 시뮬·지도도 이 제한으로 따라간다: 빼면 지도가 낙관적(99.3 % vs 97.1 %) | ARCH §5.5, CELL_MAP |
| **시뮬 no-slip + 손가락–큐브 condim 4**(torsion 0.005 m, μ 2.0) | no-slip(`noslip_iterations = 10`): 없으면 접촉이 하중에 밀려 큐브가 손에서 샘. condim 4: 실물 큐브는 고무로 싸였고 12 mm 패드라 접촉이 면 → 비틀림 마찰. 약한 칸 18/45 → 34/45, 지도 전체는 차이 작음(고침이 아니라 충실도). μ 2.5는 소용없음 | `jax_sim.world.WorldParams`, ARCH §5.5 |
| **가려짐 메우기** | 잡고 드는 동안 손이 마커를 3.5–7 s 가림. 쥔 상태(엄지 + 손가락 1·2 중 하나 ≥ 0.3 N)면 `큐브 = 손끝 중점(보낸 목표 순운동학) + 오프셋`. 쥐기 0.12 s 전에 가려진 경우는 쥠이 생기는 스텝에서 마지막 valid 프레임(1.5 s 이내, 카메라 살아 있음)으로 오프셋을 잡음. 안 맞으면 "못 봄" | `jax_robot.grasp_logic.VisionCube`, ARCH §5.5, TODO #9 |
| **D415 + 머리 임시 자리**(2026-11-28, 머리 URDF 전까지) | 카메라를 D415로 바꿈(화각 69°, IMU 없음). 최종 자리는 로봇 머리. 사용자: 목은 **몸통(가운데 기둥) 꼭대기 중앙**에서 수직으로부터 25° 기움(2026-11-28 정정). 지금 임시 자리는 이 말을 잘못 읽어 **팔 어깨 하우징 꼭대기**를 회전점으로 잡은 것으로, 보이는 칸 확인용일 뿐 실제 목 자리가 아니다. 머리 URDF가 나오면 몸통 가운데 자리로 다시 평가한다(사용자 2026-11-28: URDF 나온 뒤에). 임시 자리 = 어깨 하우징 위 0.09 m, 광축 수평 아래 55°(158/164, 어떤 yaw로는 164). "머리 앞을 보는" 25°는 0칸, "목을 따라 내려다보는" 65°는 144칸. 홀더 기하 스윕(피치 45–80°, 올림 0–0.24 m, ±0.15 m)은 최고 143칸 | `jax_description/urdf/jax.urdf.xacro`, ARCH §5.3, TODO #3 |
| (기록) **D455 임시 자리**(2026-11-27) | 최종 자리는 로봇 머리지만 머리 URDF가 없다. 홀더 기하로 피치 65° + 0.16 m 올린 자세가 스윕에서 가장 좋음(164/164). 실물 홀더(`camera_mount:=holder`, 기본 45°)는 107/164. IMU로 기울기 잡기는 사용자가 보류 | `jax_description/urdf/jax.urdf.xacro`, ARCH §5.3, TODO #3 |
| **DDS: UDP 기본, SHM은 카메라 길만** | Fast DDS 2.14 SHM은 새 참가자에 처음 쓸 때 송신 뮤텍스 안에서 333 ms를 잔다 → can_node 출력 330–400 ms 끊김 → `NeedsRearm`. UDP만이면 38 ms. 영상(1.2 MB)은 SHM 16 MB 세그먼트가 아니면 UDP에서 빠짐 → sim_node/RealSense 드라이버와 vision_node만 SHM | `docker/fastdds_*.xml`, ARCH §7.1 |
| 그 밖(2026-11-26) | 서보·AK45 대응과 부호는 v1 표(실물 확인 전), 비상정지 = 마지막 위치 유지, 잡기 = ROS 2 액션, can_node만 C++, 카메라 위치는 URDF에, 책상 높이는 파라미터 아님(사양 47.25 cm, init이 ±1 cm 검사) | ARCH §9 |

## 4. 작업 규칙

- **작업마다 기능 브랜치 + 작업 트리.** 브랜치 `bitbyte08/<작업>`(예: `bitbyte08/robot-tick`, `bitbyte08/cell-map`), 작업 트리 `/home/bit/orca/workspaces/jax/<작업>`, `bitbyte08/main`에서 갈라짐. 작업자는 rebase·push·다른 브랜치 merge를 하지 않는다.
- **통합과 게시.** 로컬 통합 브랜치 `bitbyte08/main`에 기능 브랜치를 `git merge`(merge 커밋)로 합친다. `origin/main`에는 **기능마다 직선 커밋 하나**로 올린다: 본문 끝에 `Squashed from:`으로 합친 커밋 목록을 적고(`git log origin/main` 참고), 트리는 통합 브랜치와 같다(`_coord/linearize.py`). 게시(push)는 코디네이터가 **사용자 승인 뒤에만** 한다. 게시 후 `bitbyte08/main` = `origin/main`.
- **커밋 메시지**: Conventional Commits(`feat(jax_policy): …`, `fix(dds): …`, `test(…)`, `docs: …`, `perf(…)`). 에이전트가 쓴 커밋은 끝에
  `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`.
- **시험의 무게.**
  - 제어·안전 경로(can_node, 장치 노드, init/robot_service, 체인, 시간 제한, DDS): **TDD**(실패하는 시험 먼저, RED → GREEN 기록) + **전체 시험**(가능하면 여러 번). 기존 시간 제한·안전 한계·시험 한계를 느슨하게 하지 않는다.
  - 설정·모델 교체(카메라 자세, URDF 인자, 파라미터 값): 영향 받는 패키지 시험 한 번 + 전체 한 번이면 된다.
  - 도구 스크립트(`scripts/`): TDD 없이 짧게 실제로 돌려 확인.
- **작업 트리마다 빌드 볼륨과 도메인**: `JAX_BUILD_VOLUME=jax_build_<작업>`, `-e ROS_DOMAIN_ID=<n>`(시험 컨테이너는 `docker_default` 네트워크를 같이 씀, SETUP §9.3). 지금까지 84–91을 썼다.
- **도커 예절**(여럿이 한 호스트를 쓸 때): `docker compose … run --rm test …`와 `docker run --rm`만. 남의 컨테이너(`jax_stack`, `docker-sim-1`)를 건드리지 않는다. 호스트 `/dev/shm`을 지우지 않는다(`fastdds shm clean`만). 볼륨·이미지를 지우지 않는다.
- **결과는 돌려서 보여 준다**: 숫자, 로그, 영상, RViz/MuJoCo 화면. 설명만으로 끝내지 않는다.
- 판단이 들어간 곳은 보고서에 "Ledger"(결정 — 이유 — 틀렸을 때의 대가)로 남긴다.
- 정해진 것은 ARCHITECTURE(§9 결정 표)에, 정해지지 않은 것은 [`TODO.md`](TODO.md)에 적는다.

## 5. 로드맵 A — 실물 첫 구동 (2일 목표)

순서대로 한다. 모든 단계는 **사람이 팔 옆에서 보고, 한 사람은 비상정지 명령을 준비**한 상태에서 한다:
```bash
ros2 service call /can/estop std_srvs/srv/Trigger     # 새 명령 차단 + 마지막 자세 유지 (풀기: /init)
```
명령은 dev 컨테이너에서(`docker compose -f docker/compose.yaml run --rm dev bash`, `source /build/install/setup.bash`). 스택은 SETUP §11의 `robot.launch.py`(compose `robot` 서비스 = dev + 카메라 장치).
관찰용 창: `ros2 topic echo /can/status diagnostic_msgs/msg/DiagnosticArray`, `ros2 topic echo /ak45/state sensor_msgs/msg/JointState`, RViz(`rviz:=true`: 로봇 모델이 실물을 따라 움직이는지).
`ros2 topic echo`에는 **메시지 형식을 꼭 붙인다**: 갓 띄운 CLI가 발견을 끝내기 전이면 형식 없이는 `Could not determine the type for the passed topic`으로 끝난다(2026-11-28 확인).

### A1. can0 연결 (SETUP §11)
1. USB-CAN 어댑터를 꽂고 `sudo ip link set can0 up type can bitrate 1000000`.
2. AK45·STM32 전원을 켜고 `candump can0`(dev 컨테이너).
3. 스택 실행: `ros2 launch jax_bringup robot.launch.py rviz:=true`.
- **합격**: `candump`에 0x2901–0x2904(AK45 피드백)와 0x006(압력, 100 ms)이 보임. `/can/status`에 `ak45_1`–`ak45_4`가 `NotArmed`(피드백 있음, 아직 arm 전), 버스 에러 없음. 어댑터 종류·`restart-ms`는 이때 정해서 SETUP §11 표를 채운다(지금 TBD).

### A2. 첫 `/init` (카메라 없이)
팔을 늘어뜨린 자세(모델의 모든 관절 0°)로 두고 AK45 전원을 켠다(전원을 켠 위치가 모터 0°, 프리셋은 init이 잰다).
```bash
ros2 service call /init jax_interfaces/srv/Init "{skip_table_check: true}"
```
- 이때 서보가 시작 자세로 **한 번에 점프한다**(서보는 현재 위치를 모른다). 손을 치운다.
- **합격**: `success=True`, `ready: presets [...]`, `/can/status`의 `armed=true`, 팔이 움직이지 않음, RViz 모델이 늘어진 자세.

### A3. 모터 방향(#6)과 관절–모터 축(#8)
관절마다 작은 각도(2°, 보기 어려우면 5°)를 보내 **실물과 RViz 모델이 같은 쪽으로** 도는지 본다(RViz는 URDF = 모델 부호 규약으로 그린다). 관절 이름은 `src/jax_common/config/joints.yaml`.
```bash
# 다른 창에 먼저: ros2 topic echo /ak45/command_result jax_interfaces/msg/CommandResult
#   → 명령마다 target: ak45, accepted: true, sent_id: [1]   (/servo/command_result도 같은 형식)
# AK45 1 (Isaac 0, 어깨 피치) +2°, 그리고 0°로 되돌림
ros2 topic pub --once /ak45/command sensor_msgs/msg/JointState "{name: [shoulder_pitch_to_shoulder_roll], position: [0.0349]}"
ros2 topic pub --once /ak45/command sensor_msgs/msg/JointState "{name: [shoulder_pitch_to_shoulder_roll], position: [0.0]}"
# 서보 8: 아래팔 비틀기(Isaac 4). 서보 9: 손목 꺾기(Isaac 5, 부호 −1). 2026-11-29 실물에 맞춤(#8)
ros2 topic pub --once /servo/command sensor_msgs/msg/JointState "{name: [under_arm_to_wrist_pitch], position: [0.0873]}"
```
- AK45 2(`shoulder_roll_to_shoulder_yaw`)는 한계가 0–50°라 +만 보낸다. 손가락은 `/finger/command`.
- 틀리면 `joints.yaml`의 `sign`(방향) 또는 `id`↔`joint` 대응(축)을 고치고, `jax_common`·`jax_devices` 시험 + 전체 시험. 모델 README 5.1은 원본 URDF_1109 대비 Isaac 1(어깨 롤)만 부호가 반대라고 한다 — v1의 +1과 특히 확인.
- **합격**: 14관절 모두 RViz와 같은 방향·같은 관절, 결과를 TODO #6·#8에서 ARCHITECTURE §4.3/§9로 옮김.

### A4. 서보 영점과 범위(#7)
서보마다 관절이 로봇 0°(URDF 영자세)가 되는 서보 각도를 찾는다. 모터 각도(°)로 직접 보낸다(can_node가 0–180°를 검사, arm 뒤에만 나감).
```bash
# 결과: ros2 topic echo /can/command_result jax_interfaces/msg/CommandResult  → target: servo, accepted: true, sent_id: [9]
ros2 topic pub --once /can/servo/command jax_interfaces/msg/MotorCommand "{id: [9], angle_deg: [90.0]}"
```
- 찾은 값을 `joints.yaml`의 `zero_deg`에 적는다. 특히 **F_ROT(서보 6)**: 모델이 들어올리는 동안 0° → −170°로 돌린다. 지금 임시 `zero_deg 175`(0° ↔ 175°, −170° ↔ 5°). 실물이 170°를 도는지, 부호가 맞는지 본다. 손가락 둘째 마디는 관절 0–90°만 쓴다(모델은 0–60°).
- **합격**: 서보 10개 영점 기록, F_ROT 175 → 5° 전 구간이 걸림 없이 돎. 못 돌면 경로를 다시 정해야 하므로 바로 알린다.

### A5. 책상 높이 d(#5)
어깨 피치축 → 책상 윗면을 줄자로 잰다. 사양 47.25 cm, 모델 학습 범위 ±1 cm.
- 카메라가 붙은 뒤(A7) `/init`을 `skip_table_check: false`로 부르면 `table_d_m`을 재서 ±1 cm 밖이면 거부한다.
- **합격**: |d − 47.25 cm| ≤ 1 cm(줄자), 카메라 값과 줄자 값의 차이 ≤ 5 mm. 벗어나면 책상 높이를 맞춘다(파라미터로 두지 않기로 함).

### A6. 압력 패드: 배선 순서(#1)와 ADC → N(#2), 마찰(#11)
1. **배선 순서**: `ros2 topic echo /can/pressure_raw jax_interfaces/msg/PressureRaw`를 보면서 모델 패드 순서(손가락 1·2·엄지 첫 마디, 그다음 끝 마디; `Pressure.msg`)대로 하나씩 누른다. 패드 k를 눌렀을 때 오른 바이트 위치가 j면 `pressure_order[k] = j`. finger_node 파라미터로 넣는다(`--ros-args -p pressure_order:="[...]"`, 런치에서는 `parameters`).
2. **보정**: 패드마다 아는 무게(예: 50, 100, 200, 500 g)를 올리고 바이트를 기록 → `/finger/pressure`의 `force_n`(지금은 RA12P 데이터시트 역함수)과 비교. 쥠 판정은 0.3 N, 닫기 힘 제어도 N을 쓴다. 차이가 크면 `jax_common.pressure`에 보정표를 넣는다(제어 경로라 TDD).
3. **마찰**: 큐브(고무 감싼 것)를 패드 재질 판 위에 놓고 기울여 미끄러지는 각 θ → μ = tan θ. 모델 학습값 μ 2.0(θ ≈ 63°), PLA끼리 0.3–0.5면 빠진다(모델 README 13.8). 잰 μ로 시뮬 지도를 다시 돌려 본다(`cell_map.py`의 `CONTACTS`에 항목 추가 → `--contact`).
- 압력 센서는 **3개(첫 마디: 바이트 0 가운데, 1 옆, 2 엄지)만** 연결. 바이트 0x48(≈0.3 N) 이상이어야 쥠 판정. 큐브 면으로 센서(Ø4.8 mm)를 덮으면 0 → Ø4 mm puck을 붙인다. **puck 붙인 뒤 μ(위 3번)를 꼭 측정한다.**
- 펌웨어: 압력 주기는 펌웨어 10 Hz(모델 60 Hz; `FSR_PERIOD_MS` ≤ 20 권장), 브랜치 `feature/fsr-pressure-sensors`를 보드에 올렸는지 확인.
- **합격**: 패드마다 누르면 맞는 손가락의 `/finger/pressure` 값만 오름, 0.3 N 근처에서 데이터시트와 보정 차이를 기록, θ와 μ 기록.

### A7. RealSense D415를 `robot.launch.py`에 — **코드는 됨(2026-11-28), 실물 확인만 남음**
된 것(브랜치 `bitbyte08/robot-launch`; SETUP §11):
- 이미지에 `ros-jazzy-realsense2-camera` 4.59 + `ros-jazzy-librealsense2` 2.59(V4L2 백엔드). compose **`robot` 서비스** = dev + 호스트 `/dev` 바인드 + `device_cgroup_rules` `c 81:* rmw`(video4linux), `c 189:* rmw`(USB). 시뮬 작업의 dev·sim은 그대로(장치 없음).
- `robot.launch.py`가 `realsense2_camera_node`를 직접 띄운다(namespace·이름 `camera` → `/camera/camera/...`, 시뮬과 같은 토픽): `align_depth.enable: true`, `publish_tf: false`(프레임은 URDF, frame id `camera_color_optical_frame`), 컬러·뎁스 848×480×30, `color_profile:=1280,720,30`으로 컬러만 키움, SHM 프로필(`JAX_SHM_PROFILES_FILE`, vision_node처럼), `camera:=false`면 드라이버 없이, `can_interface`(기본 can0).
- 카메라가 없으면 드라이버는 `No RealSense devices were found!`를 내며 기다리고 나머지 스택은 돈다(vcan0에서 확인, 2026-11-28).
- 참고: 1280×720이면 fx ≈ 931로 마커가 약 1.5배(848×480에서 33–41 px). 1280×720 rgb8은 2.8 MB로 SHM `maxMessageSize` 4 MB 안. D415는 **롤링 셔터**라 팔이 빨리 움직일 때 영상이 휠 수 있다(마커가 흔들리면 노출을 짧게). 정렬 뎁스는 좌우 약 31 px, 위아래 약 16 px 가장자리에 값이 없다.

**실물에서 볼 것**(카메라 꽂고 `docker compose -f docker/compose.yaml run --rm robot ...`):
1. 드라이버가 장치를 찾았는지(예상 문구: `Device with name Intel RealSense D415 was found`, `Device USB type: 3.x`, `RealSense Node Is Up!`; 이 문구는 카메라 없이 확인할 수 없었다). USB 2로 잡히면 다른 포트·케이블. 못 찾으면 SETUP §11의 순서(포트·`/dev/video*`·`privileged: true` 시험).
2. `ros2 topic hz /camera/camera/color/image_raw` ≈ 30 Hz, aligned depth도 ≈ 30 Hz.
3. `camera_info`의 `header.frame_id`가 `camera_color_optical_frame`이고 정렬 뎁스 영상의 `frame_id`도 같은지(vision_node는 컬러 영상의 frame id로 TF를 찾는다). `d`(왜곡)가 0이 아니면 vision_node가 경고한다(무시하고 K만 씀).
4. `color_profile:=1280,720,30`도 30 Hz로 나오는지.
- **도구(2026-11-29)**: 1–3을 한 번에 보는 것이 `camera.launch.py` + `camera_check`다(SETUP §11 "카메라만 확인"; CAN을 건드리지 않고 장착 자세를 몰라도 된다). 정렬 뎁스로 카메라 기울기도 잰다.
- **합격**: `camera_check` 종료 코드 0(장착 자세 전), 그리고 A8 뒤에 큐브를 기준 자리에 놓으면 `/vision/cube` `valid: true`가 ≈ 30 Hz.

### A8. 카메라 장착 자세와 외부 보정 확인(#3, #4)
- 실물 카메라가 **어디에 붙는지**에 맞춰 URDF 인자를 준다. 모델 기본값(임시 자리: 팔 어깨 하우징 위, 광축 55°)은 실물에 없는 자리다(실제 목은 몸통 가운데 꼭대기). 실물 홀더면 `camera_mount:=holder camera_pitch_deg:=<잰 각도>`(D415는 45°에서 20/164칸뿐 — 화각이 좁아 스탠드 가운데서는 오른쪽 칸이 화면 밖), 임시 자리와 같은 거치대를 만들면 기본값 그대로.
- ~~지금 런치는 카메라 xacro 인자를 넘기지 않는다~~ → **됨(2026-11-28)**: 장착 자세는 env **`JAX_XACRO_ARGS`** 하나다(예: `export JAX_XACRO_ARGS="camera_mount:=holder camera_pitch_deg:=55"` 뒤에 compose). `description.launch.py`(런치 인자 `xacro_args`, 기본값 이 env; `robot.launch.py`·`sim.launch.py`도 같은 인자), sim_node, web_node가 모두 이것을 읽고, compose가 dev·robot·sim·web에 넘긴다. 세 곳이 같은 광학 프레임 자세를 내는지 `jax_bringup/test/test_camera_mount.py`가 확인한다(1e-6). 장착 인자는 프레임만 옮기고 내부 파라미터는 드라이버 `camera_info`다. SETUP §11.
- 그 자세로 `camera_coverage.py one --mount holder --pitch <각도>`(SETUP §10.2)로 보이는 칸을 다시 본다.
- 확인: 큐브를 줄자로 잰 자리 5곳(기준 (−0.285, 0.26)과 네 모서리)에 놓고 `/vision/cube`와 비교. 설치 각도 1° 오차가 50 cm에서 약 9 mm다.
- **합격**: 위치 오차 ≤ 5 mm, yaw ≤ 3°(학습 허용치). 넘으면 장착 각도를 다시 재거나 C2(손 마커 보정)를 당긴다.

### A9. 첫 잡기: manual → vision
1. 큐브를 기준 자리 (−0.285, 0.26), yaw 0에 줄자로 놓는다. 팔은 늘어뜨린 자세, `/init` 성공 상태.
   ```bash
   ros2 action send_goal --feedback /robot/grasp jax_interfaces/action/Grasp "{cube_source: manual, dx_m: 0.0, dy_m: 0.0, yaw_deg: 0.0}"
   ```
   (제안) 처음 한 번은 큐브 없이 돌려 들어올리기·밀어 넣기 경로만 본다: grasp 단계 10 s 뒤 `failed`("no lift")로 끝나고 팔은 그 자리에 선다.
2. 카메라(A7–A8)가 되면 `{cube_source: vision}`.
- **볼 것**: 피드백 `stage`가 raise(0–8 s) → settle → push → grasp(9.9 s~) → return → done, `missing_steps`. 실물과 RViz가 같이 움직이는지. `/can/status`의 WARN/ERROR. 손가락이 큐브를 밀어내는지.
- **멈추기**: `send_goal` 창에서 Ctrl-C(취소, 그 자리 유지) 또는 `/can/estop`. 스택(Ctrl-C)을 끄면 **팔이 떨어진다** — 받치고 끈다.
- **다시 잡기**: 시작 조건이 "늘어뜨린 자세"라 ㄴ자 자세에서 바로 다시 못 한다. 지금 방법: 큐브를 받고 → 팔을 받친 채 스택을 끄면 AK45가 힘을 놓음 → 손으로 늘어뜨림 → 스택 다시 실행 → `/init`.
- **합격**: `stage: done`, `done: cube held up at the L pose (rise ≥ 4 cm …)`. 실패하면 메시지·`missing_steps`·영상(휴대폰)을 남기고 시뮬의 같은 칸과 비교한다(`cell_map.py trace`).

## 6. 로드맵 B — 소프트웨어 후속

| # | 할 일 | 방법·명령 | 합격 |
|---|---|---|---|
| B1 | **간헐 시험** `jax_sim test_sim_node_vcan::test_camera_topics`, `jax_robot test_init_vcan::test_reinit_after_reset_measures`(합친 트리에서 각각 한 번 실패, 다시 돌리면 3/3) | 바쁜 호스트에서 파일만 10번 돌려 실패율과 메시지를 잰다(SETUP §6 "파일 하나"). 원인을 찾기 전 한계를 느슨하게 하지 않는다 | 원인 기록 + 고침, 또는 부하 탓임을 수치로 |
| B2 | **`/finger|servo/state` 한 번 발행 vs 늦은 발견** → "joint state missing". 서보 상태는 명령마다 한 번(volatile)이고, Fast DDS가 robot_service를 약 3 s 늦게 짝지으면 `/init`의 그 한 번을 놓친다 | `jax_devices` 상태 발행을 `transient_local` depth 1로, robot_service·joint_state_merger 구독도 같은 QoS. TDD(늦게 뜬 구독자가 마지막 상태를 받는 시험) | 늦은 구독자 시험 GREEN, `test_grasp_vcan` 여러 번 통과 |
| B3 | **EventsExecutor는 rclpy experimental**(Jazzy 7.1.13), 실물 미시험 | 실물에서 이상하면 `robot_service.py`의 `EventsExecutor()`를 `SingleThreadedExecutor()`로 한 줄 바꿈(같은 async 코드, 60.1 Hz 측정됨) | 실물 잡기 중 `/ak45/command` ≈ 60 Hz, 체인/실제 ≈ 1.0 |
| B4 | **vision_node가 최신 TF를 읽음**(영상 stamp 시점이 아님). 움직이는 머리에 달면 틀림 | `lookup_transform(..., 영상 stamp, timeout)`, 실패하면 이유를 담은 `valid=false`. 시뮬/coverage의 움직이는 부모 지원도 함께 | 움직이는 카메라 시험에서 오차 ≤ 3 mm |
| B5 | **칸 면적의 1.3 %는 60스텝에서도 > 1 rad/s**(구석 한 곳 최대 1.73 rad/s) | 칸마다 밀어 넣기 길이를 늘림: `n = max(60, ceil(1.5·max|Δ| / (0.9·DT)))`(ANALYSIS §5 변형). `cell_map.py --patch`로 먼저 실험 | 모든 칸 최대 ≤ 1 rad/s, 지도 ≥ 98.6 % |
| B6 | **바깥 열**(doc y 0.01–0.05, 0.45–0.53)은 여전히 약함: 사전 파지 조회표가 손끝을 큐브에서 10–20 mm 비껴 둠 | 새 사전 파지 조회표나 학습이 필요(마감 범위 밖). 시연에서는 그 열을 피한다(`cells.csv` frac = 1인 칸) | — |
| B7 | **녹화기 종료 때 abort**: `c1cb4dd`의 `record_grasp_stack.sh`가 시도를 다 기록한 뒤 녹화 프로세스(`record_grasp.py record`)가 끝나며 `terminate called without an active exception`(python core dump, 종료 코드 134)으로 죽어 영상 그리기가 안 돈다. 2026-11-28 새 클론에서도 재현. 같은 때 sim_node는 SIGINT 뒤 10 s 안에 안 끝나 `kill -9`됨(`Killed`) | 우회: 같은 명령에 `-e RENDER_ONLY=1`(SETUP §10.1). 원인은 끝날 때 C++ 스레드(rclpy/DDS) 정리 순서로 보이나 미확인. 고칠 때 `record_grasp.py`의 종료 경로를 본다 | 녹화 후 그리기까지 한 명령으로, 종료 코드 0 |
| B8 | (제안) **늘어뜨린 자세로 돌아가기**가 없다. 다시 잡으려면 스택을 껐다 켬(A9) | robot_service에 1 rad/s 제한으로 0°까지 천천히 가는 동작(액션 또는 서비스), 안전 규칙 그대로. TDD | 끄지 않고 연속 두 번 잡기 |

## 7. 로드맵 C — 사용자가 미룬 것

### C1. IMU로 카메라 기울기 (보류, 사용자 2026-11-27) — **D415에는 IMU가 없다**(2026-11-28 D415로 바꿈): 이 계획은 외부 IMU를 머리에 달 때만 쓸 수 있다
> 대신 지금 되는 것(2026-11-29): `camera_check`가 **정렬 뎁스의 책상 평면**으로 피치·롤을 재고 `JAX_XACRO_ARGS` 줄을 찍는다(SETUP §11). IMU가 아니고, 실행 중 보정도 아니다. 책상이 수평이고 카메라가 고정되어 있을 때만 쓴다.

명세 `_coord/d455-imu.md`. 요약:
- 위치는 URDF 링크(`camera_parent` → `camera_mount`, `camera_xyz`), **피치·롤은 IMU로 실행 중에**(당시 D455 내장 IMU; D415는 없음) 정하고, yaw는 인자(`camera_yaw_deg`)로 준다. IMU는 중력만 보므로 **절대 피치·롤만** 알고 yaw는 모른다.
- URDF: 피치·롤을 고정하지 않고 revolute 관절(`camera_pitch_joint`, `camera_roll_joint`)로 두어 `/joint_states`로 움직임 → TF·RViz가 따라감.
- `camera_pose` 노드: `/camera/camera/accel/sample`, `/camera/camera/gyro/sample`(드라이버) → 상보 필터(가속도 = 중력, 짧은 시간은 자이로) → 관절각 ≥ 30 Hz(IMU stamp), 상태(valid, 정지/움직임, 퍼짐). IMU↔카메라 외부값은 TF/드라이버에서, 추정하지 않음.
- init_service: arm 전에 유효하고 정지한 추정이 필요. 뎁스로 잰 책상 평면 기울기와 IMU 기울기가 **2° 넘게 다르면 거부**(두 각도를 메시지에).
- 시뮬: 진짜 자세 파라미터(`camera_true_pitch_deg`, `camera_true_roll_deg`)로 그리고 가속도(중력 + 잡음 0.02 m/s², 바이어스 선택)·자이로를 100–200 Hz로 냄. 추정값을 그리기에 다시 쓰지 않음.
- vision_node는 **영상 stamp 시점 TF**(B4). 시험: 진짜 피치 40/50/60°, 롤 0/2°에서 추정 ≤ 0.3°, 큐브 위치 ≤ 5 mm, 가속도 바이어스 3°면 `/init` 거부.

### C2. 손 마커로 외부 보정 (보류)
손에 ArUco 마커를 붙이고 팔을 여러 자세로 움직인다(순운동학으로 마커의 `base_link` 자세를 앎) → 카메라로 검출 → 최소제곱으로 `base_link ← 카메라`를 푼다. IMU와 달리 **yaw와 위치까지** 푼다. TODO #4의 보정 도구가 이것이다.

### C3. 머리 URDF
**됨(2026-11-29)**: robot_v4의 목·머리를 가져와 기본값이 `camera_parent:=Head_1`이다(ARCHITECTURE §5.3). 실물에서 할 것: 목 각도를 재서 다르면 `JAX_XACRO_ARGS`의 `camera_rpy`로 맞추고(목은 돌지 않고 홀더는 없다, 사용자 2026-11-29) `camera_coverage.py one --mount default`로 보이는 칸을 다시 본다(110/164). 카메라가 인식되지 않거나 TF가 없으면 **링크 이름부터 확인**한다(v4 팔 `_3`, 목·머리 `_1`/`NECK`). 원래 계획: 머리 링크가 생기면 xacro 인자 `camera_mount:=custom`, `camera_parent:=<머리 링크>`, `camera_xyz`, `camera_rpy`(D415 원점 = 케이스 아래 나사면, x 앞·y 왼쪽·z 위)를 머리 장착값으로 바꾼다. 값은 env `JAX_XACRO_ARGS`에 넣는다(robot_state_publisher·sim_node·web_node가 같이 따른다, A8).
```bash
docker compose -f docker/compose.yaml run --rm -v /tmp/jax_coverage:/out test bash -c \
  "source /build/install/setup.bash && python3 scripts/camera_coverage.py one --mount custom \
   --parent <head_link> --xyz 'x y z' --rpy 'r p y' --name head --renders --out /out/head"
```
- 머리가 관절로 움직이면 시뮬과 coverage 도구는 거부한다(카메라를 세계에 고정) → B4와 움직이는 부모 지원이 먼저.
- **합격**: 보이는 칸 수(지금 기본값 158/164 모든 yaw, 164 어떤 yaw와 비교), 렌즈 앞 가림 0, 그 뒤 A8 확인. 사용자가 말한 목은 **몸통 가운데 꼭대기**(25°)다. `camera_coverage.py head-sweep`의 목 회전점 기본값은 아직 어깨 하우징이므로 몸통 가운데로 바꿔서 쓴다(그 작업은 머리 URDF 뒤로 미룸; 미완 변경이 작업 공간 `jax/d455`에 커밋 없이 남아 있다). D415는 좌우 화각 69°라, 몸통 가운데서 보면 팔 쪽으로 치우친 칸(옆으로 0–0.52 m) 때문에 머리를 칸 쪽으로 돌려야 할 수 있다.
