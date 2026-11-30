# JAX v2 — ROS 2 Jazzy 로봇 팔 스택

JAX 로봇 팔(AK45-36 4개 + 서보 10개 + 압력 센서 6개 + Intel RealSense D415)을 ROS 2 Jazzy 도커 컨테이너에서 돌리는 스택이다.
목표는 **실물 로봇이 책상 위 큐브를 잡아 ㄴ자 자세로 들어 올리는 것**이고, 방법은 JaxIsaacLab의 front-grasp 체인
(`team-jax/JaxIsaacLab` `artifacts/deploy_2026-11-05`: 스크립트 들어올리기 경로 + IK 조회표 + 강화학습 정책 `grasp_lift_25550`)을
그대로 쓴다. 새 학습은 하지 않는다.

지금 상태(2026-11-30): 시뮬레이터에서 전체가 돌고, **실물에서 큐브를 한 번 집어 들었다**(2026-11-29). 엄지 압력 센서가 0으로 나와 그
잡기는 "실패"로 끝났고, STM32 통신이 자주 끊긴다. 남은 일은 [`docs/HANDOFF.md`](docs/HANDOFF.md)와 [`docs/TODO.md`](docs/TODO.md).

## 실행 (다른 PC에서)

필요한 것: Ubuntu 22.04/24.04, 인터넷, 디스크 10 GB. ROS도 GPU도 설치할 필요 없다.

**1. 한 번만: 도커 설치와 내려받기**
```bash
sudo apt update && sudo apt install -y git docker.io docker-compose-v2
sudo usermod -aG docker $USER        # 그다음 로그아웃 → 로그인
git clone https://github.com/team-jax/jax_v2.git && cd jax_v2
docker compose build                 # 약 10분
```

**2. 실행** (처음 한 번은 빌드 때문에 몇 분 더 걸린다)
```bash
docker compose up sim                # 로봇 없이 시뮬레이터
docker compose up real               # 실물 로봇
```
브라우저에서 **http://localhost:8080** 을 연다. 끄려면 `Ctrl-C`. **실물은 끄면 팔 힘이 풀리니 먼저 `내리기`를 누르거나 팔을 받친다.**

| 하고 싶은 것 | 명령 |
|---|---|
| 바닥 73 cm 책상으로 시뮬 | `TABLE_CM=47.75 docker compose up sim` |
| 시뮬 카메라를 GPU로 | `RENDER_HZ=30 docker compose -f compose.yaml -f docker/gpu.yaml up sim` |
| MuJoCo 창도 띄우기 | `VIEWER=1 docker compose up sim` |
| 카메라 없이 실물(수동 잡기만) | `CAMERA=false docker compose up real` |
| STM 프레임이 자주 깨질 때 | `CAN_SAMPLE_POINT=0.875 docker compose up real` |
| 같은 네트워크의 다른 기기에서 보기 | `WEB_HOST=0.0.0.0 docker compose up real` (아무나 조종할 수 있으니 주의) |
| 코드를 고친 뒤 | 끄고 다시 `up` (알아서 다시 빌드) |

### 시뮬 순서
`큐브 놓기`를 누르고 지도에서 칸을 누르면 큐브가 거기에 놓인다(무작위는 `리셋`). 그다음 `Init` → `잡기` → `내리기`.

### 실물 순서
1. 팔을 **늘어뜨린 채** 전원을 켜고 USB(CAN, STM), 카메라(**USB 3**)를 꽂는다. 그다음 `docker compose up real`. can0는 저절로 켜진다(sudo 필요 없음).
2. `책상 높이`에 **어깨축(AK45 1번 중심) ~ 책상 윗면**을 cm로 넣는다. 바닥에서 잰 값이 아니다. 되는 범위 42.25~51.25, 48 이하를 권한다.
   `손 여유`는 손을 그만큼 높여 잡는 것이다(기본 3 mm). 손가락이 책상에 박으면 늘리고, 큐브를 놓치면 줄인다(0~10 mm).
3. Init. 팔과 함께 손의 서보 10개가 움직이니 손을 치운다(팔에만 힘을 넣으려면 `팔에만 힘`을 켠다). 책상 높이가 다르면 `카메라로는 … cm → 넣기`를 누르고 다시 Init.
4. `관제` 탭에서 `잡기`. **전원 스위치에 손을 둔다.**
5. **원하는 곳에 놓기:** `놓을 곳`을 누르고 지도에서 칸을 고르면 `잡기`가 `잡아서 놓기`로 바뀐다. 이미 들고 있으면 `놓기`.
   Init은 **팔이 늘어져 있으면** AK45 0°를 매번 새로 잡는다. 손으로 맞추려면 `STOP` → `힘 풀기` → 팔을 맞춤 → Init. 0°가 바뀌면 `보정`을 다시 한다.
6. 끝나면 `내리기`(올라온 길을 거꾸로, 큐브는 집은 자리에). `STOP`은 그 자리에서 버티는 것이고, 그 뒤에 `내리기` 또는 `힘 풀기`(팔을 받치고)를 누른다.

### 이 로봇의 값
- `preset.json`: 서보 영점. 웹 제어 탭의 `지금 자세를 0°로 저장`이 고친다. **다른 로봇이면 다시 맞춘다.**
- `robot.env`: 마커 번호와 카메라 기울기. **카메라를 다시 달았으면** 큐브를 책상에 놓고, real을 끈 채로:
  ```bash
  docker compose run --rm real docker/run.sh camera_check
  ```
  마지막에 나오는 `JAX_XACRO_ARGS` 값을 `robot.env`에 적는다.

### 안 될 때
| 보이는 것 | 할 일 |
|---|---|
| `can0 없음` | USB-CAN을 꽂고 제어 탭 `can0 올리기` → `다시 켜기` |
| `STM 응답 없음` | 잠깐이면 기다린다. 계속이면 STM을 리셋하고 Init |
| 잡기가 `joint state missing` | `팔에만 힘`을 끄고 Init |
| `marker too low` / `cube is … off the entered table height` | 책상 높이 값이 실제와 다르다 |
| `short of the cube` | 그 높이에서 팔이 안 닿는 자리다. 큐브를 가까이 |
| `vcan 을 만들 수 없음` (sim) | `sudo modprobe vcan` |
| `no cube` | 큐브 마커가 카메라 화면에 보여야 한다. 시뮬이면 `리셋`을 눌러 다시 놓는다 |
| MuJoCo 창이 안 뜸 | `docker exec jax-sim-1 grep viewer /build/logs/sim.log`로 이유를 본다. 원격(SSH)이면 창이 없고 웹만 된다 |
| 8080 포트가 쓰이는 중 | `WEB_PORT=8090 docker compose up sim` |
| 빌드 실패 | 화면에 나온 오류를 본다. 처음부터 다시: `docker volume rm jax_run_build` |

## 문서

| 문서 | 내용 |
|---|---|
| [`docs/SETUP.md`](docs/SETUP.md) | 새 Ubuntu 호스트에서 시험 통과·시뮬 시연까지 (도커, GPU, vcan0, X11, 문제 해결, 실물 호스트) |
| [`docs/HANDOFF.md`](docs/HANDOFF.md) | 지금 되는 것(검증 수치), 한 쪽 아키텍처, 결정과 이유, 작업 규칙, **로드맵(다음 할 일)** |
| [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) | 설계 원본: 노드·토픽·각도 체계·CAN 프로토콜·안전 규칙·결정 기록(§9) |
| [`docs/TODO.md`](docs/TODO.md) | 정해지지 않은 것과 임시 처리 |
| [`docs/CELL_MAP.md`](docs/CELL_MAP.md) | 큐브 칸별 잡기 성공 지도 도구 |
| `docs/superpowers/` | 구현 계획(plans 1–7)과 시뮬레이터 설계(specs) |

## 패키지

| 경로 | 한 줄 설명 |
|---|---|
| `src/jax_interfaces` | 메시지·서비스·액션 (`MotorCommand`, `CommandResult`, `Ak45Feedback`, `Pressure*`, `CubeState`, `Init`, `SetPreset`, `SimReset`, `SimFault`, `Grasp`) |
| `src/jax_can` | `can_node`(C++): SocketCAN을 여는 유일한 프로세스. 인코딩·송신 허용 목록·arm/비상정지·모터 보호·AK45 10 Hz 유지 재송신 |
| `src/jax_devices` | `ak45_node`, `finger_node`, `servo_node`: 프리셋, 로봇 각도 ↔ 모터 각도, 관절 한계, 명령 결과 중계, 압력(`/finger/pressure`) |
| `src/jax_common` | ROS 없는 공용 코드: `config/joints.yaml`(모터 ↔ 관절 ↔ Isaac 번호, 부호, 서보 영점, 한계), 압력 프레임 해석, 카메라 장착 env `JAX_XACRO_ARGS` 해석(`xacro_args`) |
| `src/jax_description` | `jax.urdf.xacro` = robot_v3 + robot_v4 목·머리 + D415(카메라 장착 xacro 인자), `description.launch.py`(robot_state_publisher) |
| `src/jax_policy` | ROS 없는 잡기 체인: 들어올리기 경로·조회표, ONNX 정책, 쥐기·들기 IK, ㄴ자 복귀, 완료 판정 |
| `src/jax_robot` | `init_service`(`/init`), `robot_service`(`/robot/grasp` 액션, 60 Hz), `joint_state_merger`(RViz용 `/joint_states`) |
| `src/jax_vision` | `vision_node`: ArUco 마커 + 정렬 뎁스 + TF → `/vision/cube` |
| `src/jax_sim` | `sim_node`: vcan0 뒤의 MuJoCo 시뮬레이터(AK45·STM32 흉내, D415 영상, `/sim/reset`, `/sim/fault`) |
| `src/jax_bringup` | `sim.launch.py`(vcan0) / `robot.launch.py`(can0 + RealSense D415 드라이버), RViz 설정, DDS·런치·카메라 장착 시험 |
| `models/` | `robot_v3`(URDF_1109 + 메시, 팔), `robot_v4`(목·머리만, 2026-11-29), `deploy`(ONNX 정책, 조회표 `.npz`) — 둘 다 JaxIsaacLab에서 가져옴(`SOURCE.md`) |
| `docker/` | `Dockerfile`(이미지 `jax:jazzy`), `compose.yaml`(dev/sim/test), Fast DDS 프로필, `entrypoint.sh` |
| `scripts/` | `test.sh`, `build.sh`, `host_setup.sh`(호스트 점검), `record_grasp_stack.sh`(시연 영상), `cell_map.py`, `camera_coverage.py` 등 |

## 개발: 시험과 시연 영상 (헤드리스)

Ubuntu 24.04 + Docker(compose v2) + NVIDIA GPU 기준(`docker/compose.yaml`). 호스트 준비가 안 되어 있으면 2번이 무엇을 할지 알려 준다(자세한 것은 [`docs/SETUP.md`](docs/SETUP.md)).
창이 필요 없고 호스트 vcan0도 필요 없다: 시험 컨테이너가 자기 네트워크에 vcan0를 만든다.

```bash
git clone https://github.com/team-jax/jax_v2.git && cd jax_v2
scripts/host_setup.sh                                                # 호스트 점검: 빠진 것과 sudo 명령을 출력만 함
docker compose -f docker/compose.yaml build dev                       # 이미지 jax:jazzy (처음 한 번, 약 4.4 GB)
docker compose -f docker/compose.yaml run --rm test scripts/test.sh   # 빌드 + 전체 시험 (약 10분)
docker compose -f docker/compose.yaml run --rm -v /tmp/jax_demo:/videos test \
  scripts/record_grasp_stack.sh /videos/recordings /videos --cell=-0.295,0.27,0   # 카메라로 잡기 1번 + 영상
```

기대 결과:
- 4번 마지막 줄: `Summary: 323 tests, 0 errors, 0 failures, 0 skipped`. 바쁜 호스트에서는 시간에 민감한 시험이 가끔 하나 실패한다 → [SETUP §9](docs/SETUP.md#9-문제-해결).
- 5번: `... SUCCESS stage=done 'done: cube held up at the L pose (rise 15.x cm)'` 그리고 `/tmp/jax_demo/`에 `cell1_..._success.webm`·`.mp4`·`.gif`, `combined.webm`, `README.md`.
  지금(`c1cb4dd`)은 기록 뒤 녹화 프로세스가 `terminate called without an active exception`으로 죽어(종료 코드 134) 영상이 안 그려진다. 같은 명령에 `-e RENDER_ONLY=1`을 붙여(`run --rm -e RENDER_ONLY=1 -v ...`) 한 번 더 돌리면 기록에서 영상을 그린다([SETUP §10.1](docs/SETUP.md#101-시연-영상-scriptsrecord_grasp_stacksh)).

MuJoCo 뷰어와 RViz 창으로 보는 대화형 시연(호스트 vcan0 + X11)은 [SETUP §7](docs/SETUP.md#7-시뮬-시연-창으로-보기)에 있다.
