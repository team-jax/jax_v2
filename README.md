# JAX v2 — ROS 2 Jazzy 로봇 팔 스택

JAX 로봇 팔(AK45-36 4개 + 서보 10개 + 압력 센서 6개 + Intel RealSense D415)을 ROS 2 Jazzy 도커 컨테이너에서 돌리는 스택이다.
목표는 **실물 로봇이 책상 위 큐브를 잡아 ㄴ자 자세로 들어 올리는 것**이고, 방법은 JaxIsaacLab의 front-grasp 체인
(`team-jax/JaxIsaacLab` `artifacts/deploy_2026-11-05`: 스크립트 들어올리기 경로 + IK 조회표 + 강화학습 정책 `grasp_lift_25550`)을
그대로 쓴다. 새 학습은 하지 않는다.

지금 상태(2026-11-28): MuJoCo 시뮬레이터 위에서 전체 스택(카메라 → `/init` → `/robot/grasp`)이 돈다.
칸별 성공률 98.6 %(164칸 × yaw 3개). **실물은 아직 한 번도 돌리지 않았다.** 다음 할 일은 [`docs/HANDOFF.md`](docs/HANDOFF.md)의 로드맵 A(실물 첫 구동)다.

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

## 빠른 시작 (헤드리스 시뮬 시연, 명령 5개)

Ubuntu 24.04 + Docker(compose v2) + NVIDIA GPU 기준. 호스트 준비가 안 되어 있으면 2번이 무엇을 할지 알려 준다(자세한 것은 [`docs/SETUP.md`](docs/SETUP.md)).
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
