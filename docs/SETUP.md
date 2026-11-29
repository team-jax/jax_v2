# SETUP — 새 Ubuntu 호스트에서 시험 통과와 시뮬 시연까지

> 작성 2026-11-28. 대상: 이 프로젝트를 처음 보는 사람이나 코딩 에이전트.
> 명령은 모두 **레포 루트**(`jax_v2/`)에서 친다. 호스트를 바꾸는 명령(`sudo`)은 직접 확인하고 친다.
> 확인한 호스트: Ubuntu 24.04.5, 커널 7.0, `docker.io` 29.1.3, `docker-compose-v2` 2.40.3, NVIDIA 드라이버 595 (open), `nvidia-container-toolkit` 1.20.2, RTX 4060 Laptop, 16코어.

## 0. 순서 한눈에

| 단계 | 무엇 | sudo | 필요한 곳 |
|---|---|---|---|
| 1 | Docker + compose v2 | 예 | 전부 |
| 2 | NVIDIA 드라이버 + nvidia-container-toolkit | 예 | 전부(시뮬 렌더링). 없으면 CPU 렌더링이라 시뮬이 느려 시험이 깨짐 |
| 3 | 호스트 vcan0 | 예 | 창으로 보는 시뮬 시연(§7)만. 시험·헤드리스 시연은 필요 없음 |
| 4 | X11 허용 | 아니오 | 창(MuJoCo 뷰어, RViz)만 |
| 5 | 이미지 빌드, 빌드 볼륨 | 아니오 | 전부 |
| 6 | 시험 | 아니오 | |
| 7–8 | 시뮬 시연(창 / 헤드리스) | 아니오 | |

`scripts/host_setup.sh`가 1–4를 점검하고, 빠진 것마다 칠 `sudo` 명령을 **출력만** 한다(스스로 sudo를 부르지 않는다). 몇 번이고 다시 돌려도 된다.

```bash
scripts/host_setup.sh            # 점검만. 끝에 "all checks passed" 또는 해야 할 명령 목록
scripts/host_setup.sh --unit     # vcan0 systemd 유닛 파일 내용을 출력 (§3)
```

## 1. Docker + compose v2

```bash
sudo apt update
sudo apt install -y docker.io docker-compose-v2
sudo usermod -aG docker "$USER"      # 다시 로그인해야 적용
```

확인:
```bash
docker compose version               # Docker Compose version 2.x  (하이픈 없는 v2)
docker run --rm hello-world          # sudo 없이 돌아야 함
```

- `docker/compose.yaml`은 compose v2용이다. 옛 `docker-compose`(v1, 하이픈)는 쓰지 않는다.
- `docker-buildx`가 없으면 빌드 때 `Docker Compose is configured to build using Bake, but buildx isn't installed` 경고가 나오고 기본(legacy) 빌더로 만든다. 그래도 된다(이 호스트가 그렇다). 경고를 없애려면 `sudo apt install -y docker-buildx`(선택).

## 2. NVIDIA 드라이버와 nvidia-container-toolkit

시뮬레이터(MuJoCo)와 RViz는 GPU로 그린다. GPU가 컨테이너에 안 들어오면 llvmpipe(CPU)로 그리는데, 그러면 약 12코어를 먹고 시뮬레이터의 50 Hz AK45 피드백이 굶어 `/init`과 잡기 시험이 깨진다(`docker/compose.yaml` 주석).

```bash
sudo ubuntu-drivers install          # 또는 특정 버전: sudo apt install nvidia-driver-595-open
sudo reboot
nvidia-smi                           # GPU 이름과 드라이버 버전이 보여야 함
```

nvidia-container-toolkit (NVIDIA 공식 apt 저장소):
```bash
curl -fsSL https://nvidia.github.io/libnvidia-container/gpgkey \
  | sudo gpg --dearmor -o /usr/share/keyrings/nvidia-container-toolkit-keyring.gpg
curl -fsSL https://nvidia.github.io/libnvidia-container/stable/deb/nvidia-container-toolkit.list \
  | sed 's#deb https://#deb [signed-by=/usr/share/keyrings/nvidia-container-toolkit-keyring.gpg] https://#g' \
  | sudo tee /etc/apt/sources.list.d/nvidia-container-toolkit.list
sudo apt update && sudo apt install -y nvidia-container-toolkit
sudo nvidia-ctk runtime configure --runtime=docker   # /etc/docker/daemon.json에 "nvidia" 런타임 추가
sudo systemctl restart docker
```

확인(이미지를 만든 뒤, §5):
```bash
docker run --rm --gpus all -e NVIDIA_DRIVER_CAPABILITIES=all jax:jazzy nvidia-smi -L
#   GPU 0: NVIDIA GeForce RTX 4060 Laptop GPU (UUID: ...)
docker compose -f docker/compose.yaml run --rm test python3 -c \
  "import mujoco; from OpenGL import GL; c = mujoco.GLContext(64, 64); c.make_current(); print(GL.glGetString(GL.GL_RENDERER).decode())"
#   NVIDIA GeForce RTX 4060 Laptop GPU/PCIe/SSE2        <- 좋음
#   llvmpipe (LLVM ...)                                  <- GPU가 안 들어옴: §9.6
```

- 이미지에는 NVIDIA EGL 벤더 파일(`/usr/share/glvnd/egl_vendor.d/10_nvidia.json`)이 들어 있고, `MUJOCO_GL=egl`이 기본이다.
- dev·sim 서비스는 하이브리드 노트북용 PRIME 오프로드 변수(`__NV_PRIME_RENDER_OFFLOAD=1`, `__GLX_VENDOR_LIBRARY_NAME=nvidia`)로 창(GLX)도 NVIDIA에서 그린다.

## 3. vcan0 (호스트, 창으로 보는 시연용)

창으로 보는 시연(§7)에서는 sim 컨테이너(시뮬레이터)와 dev 컨테이너(스택)가 **호스트 네트워크**의 같은 `vcan0`를 쓴다. 시험 컨테이너는 자기 네트워크에 vcan0를 따로 만들므로(§6) 이 단계가 필요 없다.

```bash
sudo modprobe vcan
sudo ip link add dev vcan0 type vcan && sudo ip link set vcan0 txqueuelen 1000 up
ip -details link show vcan0          # vcan0: <NOARP,UP,LOWER_UP> mtu ... state UNKNOWN ... qlen 1000, 다음 줄 link/can, 그다음 vcan ...
```

`txqueuelen 1000`: 기본(0)이면 한 번에 몰린 프레임이 `ENOBUFS`로 버려질 수 있다.

**재부팅하면 사라진다.** 두 가지 방법이 있고, **systemd 유닛을 권한다**: Ubuntu 데스크톱은 NetworkManager를 쓰고 systemd-networkd는 꺼져 있다. vcan 하나 때문에 networkd를 켜면 네트워크 관리자가 둘이 된다. 유닛은 그 자체로 끝나고 몇 번 돌려도 같다.

(권장) systemd 유닛 — `scripts/host_setup.sh --unit`이 같은 내용을 출력한다:
```bash
scripts/host_setup.sh --unit | sudo tee /etc/systemd/system/jax-vcan0.service
sudo systemctl daemon-reload
sudo systemctl enable --now jax-vcan0.service
systemctl status jax-vcan0.service   # active (exited)
```
```ini
[Unit]
Description=JAX simulator virtual CAN interface vcan0
After=network-pre.target

[Service]
Type=oneshot
RemainAfterExit=yes
ExecStartPre=/usr/sbin/modprobe vcan
ExecStart=/bin/sh -c 'ip link show vcan0 >/dev/null 2>&1 || ip link add dev vcan0 type vcan'
ExecStart=/usr/sbin/ip link set vcan0 txqueuelen 1000 up
ExecStop=/usr/sbin/ip link delete vcan0

[Install]
WantedBy=multi-user.target
```

(대안) 이미 systemd-networkd를 쓰는 서버라면 `/etc/systemd/network/80-vcan0.netdev`(`[NetDev]` `Name=vcan0`, `Kind=vcan`)와 같은 이름의 `.network` 파일로도 된다. 이 호스트에서는 시험하지 않았다.

## 4. X11 (MuJoCo 뷰어, RViz 창)

```bash
echo $DISPLAY                        # 예: :0 또는 :1. 비어 있으면 데스크톱 세션의 터미널이 아님
xhost +local:docker                  # 로컬 컨테이너가 X 서버에 붙게 허용 (로그아웃하면 풀림)
```

- compose는 `DISPLAY=${DISPLAY:-:0}`와 `/tmp/.X11-unix`를 dev·sim에 넘긴다. 디스플레이가 `:1`이면 `DISPLAY`가 설정된 셸에서 compose를 부른다.
- 다 쓰면 `xhost -local:docker`로 되돌린다.
- SSH 등 창이 없는 곳에서는 §8(헤드리스)을 쓴다.

## 5. 이미지와 빌드 볼륨

```bash
docker compose -f docker/compose.yaml build dev        # 이미지 jax:jazzy (dev·sim·test가 같은 이미지)
docker image ls jax:jazzy                               # 약 4.4 GB
```

- 기반은 `ros:jazzy-ros-base`, 추가로 can-utils, pinocchio, rviz2, xacro, realsense2-description, MuJoCo 4.0.1, onnxruntime 1.20.1 등(`docker/Dockerfile`). 캐시 없이 처음 빌드하면 약 10분(내려받기 포함, 2026-11-28 새 클론에서 확인).
- 소스는 컨테이너의 `/ws`에 그대로 붙고(bind mount), **빌드 산출물은 도커 볼륨**(`/build`: `build/`, `install/`, `log/`, `test_results/`)에 있다. 레포에는 빌드 파일이 생기지 않는다.
- 볼륨 이름은 `JAX_BUILD_VOLUME`(기본 `jax_build`)이다. **작업 트리(worktree)마다 볼륨을 따로 쓴다.** 소스가 다른 두 트리가 한 볼륨에 빌드하면 colcon 산출물이 섞인다. 볼륨은 처음 쓸 때 저절로 생긴다.
  ```bash
  JAX_BUILD_VOLUME=jax_build_mylane docker compose -f docker/compose.yaml run --rm test scripts/test.sh
  docker volume ls | grep jax_build
  ```
- 컨테이너 안에서 빌드만: `scripts/build.sh`(colcon, RelWithDebInfo). 인자는 colcon에 넘어간다(`scripts/build.sh --packages-select jax_robot`).
- compose 프로젝트 이름은 `docker`(compose 파일이 있는 폴더 이름)라서 컨테이너는 `docker-sim-1`, `docker-test-run-<id>`, 네트워크는 `docker_default`다. 어느 작업 트리에서 띄워도 같은 네트워크를 쓴다 → §9.3.
- compose가 없는 PC: `scripts/docker.sh build|dev|test`. 볼륨이 `jax_build`로 고정이고 `--gpus`를 넘기지 않으므로(CPU 렌더링) 비상용이다.

## 6. 시험

```bash
docker compose -f docker/compose.yaml run --rm test scripts/test.sh
```

`scripts/test.sh`가 하는 일: 컨테이너 자기 네트워크에 `vcan0` 만들기(test 서비스는 `NET_ADMIN`, 호스트 네트워크는 건드리지 않음) → `fastdds shm clean` → `scripts/build.sh` → `colcon test` → `colcon test-result --verbose`.

- 기대 결과(마지막 줄): `Summary: 323 tests, 0 errors, 0 failures, 0 skipped`. 걸린 시간: 빈 볼륨에서 빌드(약 1분) 포함 약 10분(16코어, 2026-11-28 새 클론에서 9분 46초).
- 종료 코드: 모두 통과면 0, 실패·에러가 하나라도 있으면 1(`colcon test-result`), 빌드가 깨지면 그 전에 0이 아닌 값.
- 결과 파일은 볼륨의 `/build/test_results/<패키지>/`에 있다.
- 여러 작업을 동시에 돌리면 볼륨과 도메인을 나눈다(§9.3):
  ```bash
  JAX_BUILD_VOLUME=jax_build_mylane docker compose -f docker/compose.yaml run --rm -e ROS_DOMAIN_ID=91 test scripts/test.sh
  ```

**패키지만**: 인자가 빌드와 시험 둘 다에 넘어간다. `--packages-select`는 의존 패키지를 빌드하지 않으므로, 그 볼륨에 전체 빌드가 한 번 있어야 한다(전체 시험이나 `scripts/build.sh`를 먼저).
```bash
docker compose -f docker/compose.yaml run --rm test scripts/test.sh --packages-select jax_robot
docker compose -f docker/compose.yaml run --rm test scripts/test.sh --packages-select jax_can jax_devices
```
- **주의: 마지막 `Summary: N tests …` 줄은 고른 패키지만이 아니다.** `colcon test-result`가 볼륨의 `/build/test_results` 전체(전에 돌린 다른 패키지 결과 포함)를 센다. 2026-11-28 확인: `--packages-select jax_common jax_description`(시험 13개) 뒤에도 `Summary: 323 tests`. 고른 패키지의 결과는 그 위의 pytest/ctest 줄(`12 passed`, `100% tests passed`)이나 아래 "패키지 하나의 결과만 보기"로 보고, 종료 코드도 남은 옛 실패를 함께 센다. 옛 결과를 없애려면 전체 시험을 다시 돌린다.

**파일 하나 / 시험 하나** (pytest 직접, 빌드가 볼륨에 있어야 함):
```bash
docker compose -f docker/compose.yaml run --rm test bash -c \
  "ip link add dev vcan0 type vcan && ip link set up vcan0 && source /build/install/setup.bash && \
   cd src/jax_robot && python3 -m pytest -v test/test_grasp_vcan.py -k sim_truth"
#   test_grasp_sim_truth_reaches_done PASSED, test_sim_truth_grasp_runs_in_real_time_on_half_a_core PASSED (약 45 s)
```

패키지별 시험 수와 걸린 시간(2026-11-28 새 클론, colcon 결과 수 기준; `jax_can`은 gtest·pytest 파일 단위 7개):

| 패키지 | 시험 | 시간 | 무엇을 | 비고 |
|---|---|---|---|---|
| `jax_can` | 7 | 45 s | gtest(프로토콜, guard, SocketCAN, HandoffQueue, PeriodicThread) + vcan 통합(18) + DDS 멈춤 주입(LD_PRELOAD, 2) | |
| `jax_sim` | 67 | 1분 23초 | 에뮬레이터, 카메라, 세계, sim_node(vcan) | GPU 렌더링 |
| `jax_devices` | 24 | 48 s | 장치 노드 코어 + vcan 통합 | |
| `jax_robot` | 79 | 5분 18초 | init/robot_service 논리 + **`test_grasp_vcan.py`**(시뮬 위 실제 잡기 15개) | 시간에 민감 |
| `jax_policy` | 49 | 8 s | 체인, 관측, ONNX, **`test_chain_mujoco`**(MuJoCo 폐루프) | |
| `jax_vision` | 70 | 39 s | 검출(합성 영상), vision_node, 시뮬 진실 대비 오차 | SHM 프로필 |
| `jax_bringup` | 14 | 28 s | 런치, DDS 프로필, storm guard | |
| `jax_common`, `jax_description` | 12, 1 | 2 s | 관절 표·압력, xacro | |

패키지 하나의 결과만 보기(볼륨에 남은 결과에서):
```bash
docker compose -f docker/compose.yaml run --rm test bash -c \
  "source /opt/ros/jazzy/setup.bash && colcon test-result --test-result-base /build/test_results/jax_robot --verbose"
#   Summary: 79 tests, 0 errors, 0 failures, 0 skipped
```

## 7. 시뮬 시연 (창으로 보기)

필요: §2 GPU, §3 호스트 vcan0, §4 X11, §5 이미지. 터미널 셋.

**터미널 1 — 시뮬레이터(MuJoCo 뷰어 창):**
```bash
xhost +local:docker
docker compose -f docker/compose.yaml up sim
```
sim 서비스는 먼저 `scripts/build.sh`로 볼륨에 빌드하고, `sim_node`를 `viewer:=true`, `can_interface:=vcan0`로 띄운다. 로그에 `sim_node on vcan0: AK45 power-on offsets ...`가 나오고 팔·책상·큐브가 있는 뷰어 창이 뜨면 준비된 것이다. **빌드가 끝나기 전에 다른 컨테이너에서 같은 볼륨으로 빌드하지 않는다.** 뷰어에서 마우스로 큐브를 끌어 옮길 수 있다.

**터미널 2 — 스택 + RViz:**
```bash
docker compose -f docker/compose.yaml run --rm dev bash -c \
  "source /build/install/setup.bash && ros2 launch jax_bringup sim.launch.py rviz:=true"
```
can_node(vcan0), 장치 노드 셋, robot_state_publisher, vision_node, init_service, robot_service, joint_state_merger, RViz2(로봇 모델, TF, 컬러 영상, 체인이 쓰는 큐브 마커)가 뜬다.

**터미널 3 — 명령:**
```bash
docker compose -f docker/compose.yaml run --rm dev bash
source /build/install/setup.bash

# 큐브를 칸에 놓고 로봇 전원을 껐다 켬(팔이 늘어짐). 좌표는 모델 README 문서 좌표(m, °)
ros2 service call /sim/reset jax_interfaces/srv/SimReset "{random_cube: false, x: -0.295, y: 0.27, yaw_deg: 0.0, seed: -1}"
sleep 5                                         # AK45 부팅 침묵 + 피드백이 다시 들어올 때까지

ros2 service call /init jax_interfaces/srv/Init "{skip_table_check: false}"
#   success=True, message='ready: presets [...] deg (measured motors [1, 2, 3, 4]), table 47.2 cm'

ros2 action send_goal --feedback /robot/grasp jax_interfaces/action/Grasp "{cube_source: vision}"
#   피드백: stage raise → settle → push → grasp → return → done, 약 15 s
#   결과: success: true, stage: done, message: 'done: cube held up at the L pose (rise 15.x cm)'
```

큐브 출처 셋:
```bash
# 카메라(vision_node의 /vision/cube): 기본
ros2 action send_goal --feedback /robot/grasp jax_interfaces/action/Grasp "{cube_source: vision}"
# 시뮬레이터의 진짜 큐브 위치(/sim/truth/cube, 시뮬 전용)
ros2 action send_goal --feedback /robot/grasp jax_interfaces/action/Grasp "{cube_source: sim_truth}"
# 카메라 없이: 큐브가 기준 (-0.285, 0.26) + (dx, dy)에 있다고 가정. 먼저 큐브를 그 자리에 둔다
ros2 service call /sim/reset jax_interfaces/srv/SimReset "{random_cube: false, x: -0.285, y: 0.26, yaw_deg: 0.0, seed: -1}"
sleep 5 && ros2 service call /init jax_interfaces/srv/Init "{skip_table_check: false}"
ros2 action send_goal --feedback /robot/grasp jax_interfaces/action/Grasp "{cube_source: manual, dx_m: 0.0, dy_m: 0.0, yaw_deg: 0.0}"
# 무작위 칸(reach 164칸 중 하나, yaw ±45°)
ros2 service call /sim/reset jax_interfaces/srv/SimReset "{random_cube: true, seed: -1}"
```

- **다시 잡으려면** 늘어진 자세부터: `/sim/reset` → `sleep 5` → `/init` → `/robot/grasp`. 완료 뒤(ㄴ자 자세) 바로 다시 보내면 시작 조건("14관절이 0에서 3° 이내")에 걸려 `aborted`.
- **취소**: `send_goal` 터미널에서 Ctrl-C → `canceled`, 팔은 그 자리 유지.
- **비상정지**: `ros2 service call /can/estop std_srvs/srv/Trigger` → 새 목표를 막고 마지막 AK45 목표를 계속 재송신(팔 유지). 풀려면 `/init`부터.
- 잘 되는 칸(ROS 스택에서 확인): (−0.295, 0.27) yaw 0, (−0.375, 0.43) yaw 30, (−0.335, 0.33) yaw −30. 약한 칸: 바깥 열(doc y ≤ 0.05 또는 ≥ 0.45)과 왼쪽 먼 구석(x ≤ −0.375, y ≤ 0.19) → [`CELL_MAP.md`](CELL_MAP.md).
- 끝내기: 각 터미널 Ctrl-C, `docker compose -f docker/compose.yaml stop sim`.
- 같은 LAN에 다른 ROS 2가 있으면 셋 모두에 같은 `-e ROS_DOMAIN_ID=<n>`을 준다. `up`은 `-e`를 받지 않으므로 sim은 `docker compose -f docker/compose.yaml run --rm -e ROS_DOMAIN_ID=<n> sim`으로 띄운다(§9.3).

**웹 관제 화면 (선택, 터미널 4):** 로봇 옆에서 노트북·태블릿 브라우저로 보고 조작한다(ARCHITECTURE §5.6).
```bash
docker compose -f docker/compose.yaml up web
```
- sim의 빌드가 끝난 뒤 띄운다(같은 볼륨에 `scripts/build.sh`를 돈다). 로그에 `web_node on http://0.0.0.0:8080`이 나오면 `http://<로봇 PC>:8080`(이 PC에서는 `http://localhost:8080`). 인터넷은 필요 없다.
- 위: 상태 점 SIM/REAL · CAN · ARMED · GRASP(초록 정상, 노랑 진행/주의, 빨강 STOP/오류)와 STOP. 가운데: 책상 카메라(인식한 큐브 초록 테두리, 체인이 쓰는 큐브 주황), 3D 로봇(드래그 회전, 휠 확대), 버튼. 아래: AK45 1–4 각도(Init 전에는 —), 압력 6개(쥐면 초록).
- 순서: 리셋(시뮬만, 무작위 칸) → 5 s 기다림 → Init(✓가 뜰 때까지) → 출처 카메라 / 실제값(시뮬만) / 수동(dx, dy, yaw) → 잡기. 취소는 진행 중에만. 응답은 버튼 아래 한 줄로 4 s.
- STOP(`/can/estop`)은 언제나 누를 수 있다. 연결이 끊기면 위에 "연결 끊김", STOP 테두리가 깜빡인다(웹 STOP 불가). 비상정지의 최종 수단은 실물 스위치다.
- 잡기를 보낸 브라우저가 끊기고 2 s 안에 다시 붙지 않으면 서버가 잡기를 취소한다(팔은 그 자리). 덮개를 닫은 노트북은 끊김을 알아채는 데 약 2.3 s가 더 걸린다(시험: 4.3 s 뒤 취소).
- 도메인을 나눴으면 `docker compose -f docker/compose.yaml run --rm -e ROS_DOMAIN_ID=<n> web`. 카메라 장착 자세는 스택과 같은 env `JAX_XACRO_ARGS`(예: `"camera_mount:=holder camera_pitch_deg:=55"`)를 compose를 부르는 셸에 export한다: robot_state_publisher·sim_node·web_node가 모두 그것을 읽는다(§11).
- 끄기: Ctrl-C 또는 `docker compose -f docker/compose.yaml stop web`. 웹이 꺼져도 스택은 그대로 돈다.

## 8. 시뮬 시연 (헤드리스, 컨테이너 하나)

창도 호스트 vcan0도 없이 §7과 같은 명령을 시험 컨테이너 하나에서 돌린다(SSH, 에이전트, CI). 시험 컨테이너는 자기 네트워크에 vcan0를 만들고, 다른 시험 컨테이너와 섞이지 않게 발견 범위를 자기 컨테이너로 줄인다.

```bash
docker compose -f docker/compose.yaml run --rm test bash -c '
  ip link add dev vcan0 type vcan && ip link set vcan0 txqueuelen 1000 up
  source /opt/ros/jazzy/setup.bash && fastdds shm clean >/dev/null
  scripts/build.sh >/tmp/build.log 2>&1 && source /build/install/setup.bash
  export ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST
  cd /tmp
  FASTRTPS_DEFAULT_PROFILES_FILE=$JAX_SHM_PROFILES_FILE ros2 run jax_sim sim_node --ros-args -p can_interface:=vcan0 >/tmp/sim.log 2>&1 &
  sleep 8
  ros2 launch jax_bringup sim.launch.py >/tmp/stack.log 2>&1 &
  sleep 15
  ros2 service call /sim/reset jax_interfaces/srv/SimReset "{random_cube: false, x: -0.295, y: 0.27, yaw_deg: 0.0, seed: -1}"
  sleep 5
  ros2 service call /init jax_interfaces/srv/Init "{skip_table_check: false}"
  ros2 action send_goal /robot/grasp jax_interfaces/action/Grasp "{cube_source: vision}"
'
```

- sim_node는 카메라 영상을 내므로 SHM 프로필(`$JAX_SHM_PROFILES_FILE`)로 띄운다. 나머지는 compose가 넣은 UDP 기본값이다(§9.2).
- 약 1분 걸린다(빌드가 볼륨에 있을 때). 기대 출력(2026-11-28 새 클론에서 그대로 돌린 결과):
  ```
  jax_interfaces.srv.SimReset_Response(success=True, message='robot power-cycled, cube placed', ak45_offset_deg=[...])
  jax_interfaces.srv.Init_Response(success=True, message='ready: presets [82.6, 15.7, 156.6, 113.7] deg (measured motors [1, 2, 3, 4]), table 47.2 cm', ...)
  Goal accepted with ID: ...
  Result:
      success: true
  stage: done
  message: 'done: cube held up at the L pose (rise 15.3 cm)'
  handover_state_json: '{"arm_q_deg": [...], ...}'
  Goal finished with status: SUCCEEDED
  ```
- 여러 작업이 동시에 돌면 `run --rm -e ROS_DOMAIN_ID=<n> test`처럼 도메인을 준다(§9.3).
- 영상까지 남기려면 §10.1의 `record_grasp_stack.sh`가 같은 일을 한다.

## 9. 문제 해결

### 9.1 죽은 Fast DDS 공유 메모리 파일 (zombie SHM)
- 증상: 새 노드가 시작에서 영원히 멈춤(`init_service`가 `Node.__init__`를 못 넘음, `ros2` 명령이 응답 없음). 죽은 컨테이너(SIGKILL, `docker kill`)가 `/dev/shm`에 남긴 파일 때문에 `SharedMemTransport::OpenInputChannel`에서 기다린다.
- 해결: 컨테이너 안에서 `fastdds shm clean`. **주인이 사라진 파일만** 지우므로 다른 컨테이너가 돌고 있어도 안전하다. dev·sim은 `docker/entrypoint.sh`가, 시험은 `scripts/test.sh`가 시작할 때 이미 한다.
  ```bash
  docker compose -f docker/compose.yaml run --rm dev fastdds shm clean     # dev는 ipc: host → 호스트 /dev/shm
  ```
  출력(entrypoint가 한 번, 명령이 한 번 더 돈다. 시험 컨테이너에서 본 모양):
  ```
  shm.clean:
  0 ports in use
  0 segments in use
  0 zombie ports cleaned
  0 zombie segments cleaned
  ```
- **하지 말 것**: 호스트에서 `rm /dev/shm/fastrtps_*`. 돌고 있는 참가자의 파일까지 지워 다른 스택이 깨진다.
- 시험 컨테이너는 자기 `/dev/shm`(1 GB)을 쓰고, dev·sim은 `ipc: host`라 호스트 `/dev/shm`을 같이 쓴다.

### 9.2 DDS 프로필: UDP가 기본, SHM은 카메라 길에만
- 기본: 모든 프로세스가 `FASTRTPS_DEFAULT_PROFILES_FILE=/ws/docker/fastdds_udp.xml`(UDPv4만). 예외: 영상을 내는 쪽(sim 서비스의 sim_node, 실물에서는 RealSense 드라이버)과 받는 쪽(vision_node)만 `docker/fastdds_shm.xml`(16 MB SHM 세그먼트). vision_node는 `vision.launch.py`가 `JAX_SHM_PROFILES_FILE`(compose가 넣음)을 읽어 받는다.
- 제어 노드를 SHM에 두면: 새 참가자(예: `ros2` 명령 한 번)가 들어올 때 Fast DDS 2.14가 참가자 송신 뮤텍스 안에서 333 ms를 자서 `can_node`의 출력이 330–400 ms 끊긴다 → 무장 중이면 `NeedsRearm`, 잡기 중이면 `finger pressure stale`(ARCHITECTURE §7.1).
- vision_node가 SHM이 아니면: 1.2 MB 영상이 UDP로 가고, 바쁘면 무더기로 빠져 `/vision/cube`가 듬성해진다.
- 컨테이너 사이 SHM은 `ipc: host`가 필요하다(dev·sim에 있음). 없으면 발견은 되는데 데이터가 오지 않는다.
- compose 밖에서 돌리면 두 변수를 직접 넣는다.

### 9.3 ROS_DOMAIN_ID 격리
- dev·sim은 `network_mode: host`이고 도메인을 정하지 않으므로 **도메인 0**이다. 같은 호스트나 LAN의 다른 ROS 2와 섞일 수 있다.
- test 서비스의 기본은 77이다. 모든 시험 컨테이너는 `docker_default` 브리지 네트워크를 같이 쓰므로, **동시에 돌리는 작업마다 다른 도메인**을 준다: `run --rm -e ROS_DOMAIN_ID=<n> test ...`. 지금까지 쓴 값: 77(기본), 84–91(작업별).
- 섞였는지 보기: `ros2 node list`에 모르는 노드가 보이거나 노드 이름이 둘씩 나옴.

### 9.4 DISPLAY / xhost
- `Authorization required, but no authorization protocol specified`, `could not connect to display`, sim_node의 `GLFW cannot initialise (no DISPLAY / window system?)` → 호스트에서 `xhost +local:docker`, `echo $DISPLAY` 확인 후 그 셸에서 compose.
- 창이 필요 없으면 §8.

### 9.5 vcan0가 없음
- can_node: `vcan0: no such interface: ...` 또는 `vcan0: interface is down (...)`로 종료 코드 1. sim_node: `cannot open vcan0: ...`.
- 창 시연(호스트 네트워크): 호스트에서 `ip link show vcan0` → 없으면 §3. 시험 컨테이너: `scripts/test.sh`가 만든다(`NET_ADMIN`).
- `another sim_node already runs on vcan0`: 같은 네트워크 네임스페이스에 시뮬레이터가 이미 있다(인터페이스마다 하나). 호스트 vcan0에서는 `docker ps`로 `docker-sim-1`이 이미 도는지 본다.

### 9.6 GPU / EGL
- `could not select device driver "nvidia" with capabilities: [[gpu]]` → toolkit이 없거나 `nvidia-ctk runtime configure` + `systemctl restart docker`를 안 함(§2).
- §2의 렌더러 확인에서 `llvmpipe` → CPU 렌더링. 시험이 `NoFeedback`, `no feedback`, `too few feedback samples`로 깨진다. `NVIDIA_DRIVER_CAPABILITIES=all`(compose에 있음)과 `--gpus all`을 확인한다.
- 노트북에서 창만 느리면 PRIME 오프로드 변수(compose dev·sim에 있음)를 확인한다.

### 9.7 바쁜 호스트에서 깨지는 시험
- 시뮬 위 통합 시험은 실시간이다. 다른 컨테이너가 많이 돌면(부하 15–40/16코어) 안전 검사가 제대로 걸려서 실패한다: `no /finger/command_result within 0.5 s`, `joint state missing`, `jax_sim test_feedback_steady_while_image_subscribers_join`(655 < 675 프레임), `jax_devices test_pressure_topic`(1 s에 4 < 8개) — 부하 15–24에서 본 것(`_coord/robot-tick-report.md`). `uptime`으로 부하를 보고, 조용할 때 그 파일만 다시 돌린다(§6).
- 알려진 간헐 실패: `jax_sim test_sim_node_vcan::test_camera_topics`, `jax_robot test_init_vcan::test_reinit_after_reset_measures`(각각 한 번씩 실패, 다시 돌리면 3/3) → [HANDOFF 로드맵 B1](HANDOFF.md#6-로드맵-b--소프트웨어-후속).

## 10. 도구

모두 시험 컨테이너에서 돈다(GPU, MuJoCo, onnxruntime, pinocchio, cv2가 있음). 결과 폴더는 호스트 폴더를 붙인다. `camera_coverage.py`는 빌드한 패키지를 import하므로 그 볼륨에 빌드가 있어야 한다(§6을 한 번 돌렸으면 됨).
컨테이너는 root로 돌아서 `camera_coverage.py`·`cell_map.py`가 쓴 파일은 **root 소유**가 된다(`record_grasp_stack.sh`는 끝에 레포 주인에게 돌려줌). 내 소유로 받으려면 `run --rm --user "$(id -u):$(id -g)" -e HOME=/tmp …`로 돌린다(`cell_map.py`로 확인).

### 10.1 시연 영상: `scripts/record_grasp_stack.sh`
컨테이너 안에서 vcan0·빌드·sim_node·`sim.launch.py`를 띄우고, 칸마다 `/sim/reset` → `/init` → `/robot/grasp`(기본 `vision`)를 진짜로 돌리며 기록한 뒤, 스택을 끄고 영상을 그린다.
```bash
OUT=/tmp/jax_demo
docker compose -f docker/compose.yaml run --rm -v "$OUT":/videos test \
  scripts/record_grasp_stack.sh /videos/recordings /videos --cell=-0.295,0.27,0 --tries 3
```
- 칸: `--cell=[이름=]x,y,yaw`(문서 좌표 m, °). 음수 때문에 `=`로 붙인다. 여러 번 줄 수 있다. 칸마다 최대 `--tries`번, 첫 성공에서 멈춘다(`--all-tries`면 전부). 큐브 출처: `--source vision|sim_truth|manual`.
- 결과(`$OUT`): 시도마다 `<칸>_try<n>_success.webm|.mp4|.gif`(실패는 `_FAILED`), 성공을 이은 `combined.webm|.mp4`, 표가 든 `README.md`. 기록(`recordings/*.pkl`, `manifest.json`, `logs/`)이 남아 다시 그릴 수 있다: `-e RENDER_ONLY=1 -e RENDER_ARGS="--azimuth 240 --distance 1.2"`.
- 기록 약 1분 + 그리기 약 1분(칸 하나, 빌드가 볼륨에 있을 때). 화면 구성: 왼쪽 3인칭 MuJoCo(기록한 진실 상태를 다시 그림), 오른쪽 카메라(D415) 영상 + 검출, 아래 단계·체인 시간·큐브 높이·결과. `OpenCV: FFMPEG: tag 0x30385056/'VP80' is not supported ...` 경고는 무시해도 된다(.webm은 나온다).
- **알려진 문제(`c1cb4dd`): 시도를 다 기록한 뒤 녹화 프로세스가 끝나면서 죽는다.**
  ```
  [record_grasp ...] cell1_...: SUCCESS stage=done 'done: cube held up at the L pose (rise 15.5 cm)' (...)
  terminate called without an active exception
  /ws/scripts/record_grasp_stack.sh: line 56:   475 Aborted   (core dumped) ... python3 "$here/record_grasp.py" record ...
  ```
  종료 코드 134, 영상은 안 그려지지만 기록(`recordings/`)은 남는다. **같은 명령에 `-e RENDER_ONLY=1`을 붙여 다시 돌리면 그린다**(스택을 띄우지 않음, 약 1분):
  ```bash
  docker compose -f docker/compose.yaml run --rm -e RENDER_ONLY=1 -v "$OUT":/videos test \
    scripts/record_grasp_stack.sh /videos/recordings /videos --cell=-0.295,0.27,0
  #   [render] cell1_x-0.295_y+0.270_yaw+0_try1_success: 649 frames (21.6 s) in 64 s, max cube height 16.6 cm
  ```
  2026-11-28 새 클론에서 그대로 재현했고 우회로 영상을 얻었다. 원인 고침은 [HANDOFF 로드맵 B7](HANDOFF.md#6-로드맵-b--소프트웨어-후속).
- 지금 근거로 쓰는 영상: `/home/bit/orca/workspaces/jax/_coord/videos_final/`(4칸 4/4 성공, 예전 약한 칸 (−0.415, 0.17, 15°) 포함, `combined.webm`). 예전 3/3: `_coord/videos/`.

### 10.2 카메라가 보는 칸: `scripts/camera_coverage.py`
reach 164칸 × yaw 7개에 큐브를 놓고 시뮬레이터로 D415 영상을 그려 실제 검출기를 돌린다.
```bash
OUT=/tmp/jax_coverage
docker compose -f docker/compose.yaml run --rm -v "$OUT":/out test bash -c \
  "source /build/install/setup.bash && python3 scripts/camera_coverage.py one --out /out/default"
#   지금 모델 기본값(D415, 목 위 머리 임시 자리): 158/164칸이 yaw 7개 모두, 164칸이 어떤 yaw에서 보임
```
- 다른 자리: `one --mount holder --pitch 45`, 머리 장착: `one --mount custom --parent <link> --xyz "x y z" --rpy "r p y" --name head --renders`. 홀더 피치 비교: `sweep`. 임시 자리 찾기: `pose-sweep`(홀더 기하 피치 × 올림 × base y/x 옮김), `head-sweep`(어깨 하우징 꼭대기를 목 회전점으로 한 머리, 피치별, (a)·(b) 렌더). RViz에 칸 표시: `rviz --csv /out/default/cells.csv`(호스트 RViz에 보내려면 `docker run`에 `--network host --ipc host`).
- 결과: `summary.md`, `cells.csv`, `topview/*.png`, `renders/`. D415 결과는 `/home/bit/orca/workspaces/jax/_coord/coverage_d415/REPORT.md`, D455 기록은 `_coord/coverage/REPORT.md`.

### 10.3 칸별 잡기 성공 지도: `scripts/cell_map.py`
ROS 없이 체인 + MuJoCo를 칸마다 직접 돌린다(AK45 1 rad/s 추종 포함, 기본). 사용법은 [`CELL_MAP.md`](CELL_MAP.md).
```bash
OUT=/tmp/jax_cellmap
docker compose -f docker/compose.yaml run --rm -v "$OUT":/out test \
  python3 scripts/cell_map.py map --out /out --sensing ideal --limit 3      # 칸 3개 빠른 확인
docker compose -f docker/compose.yaml run --rm -v "$OUT":/out test \
  python3 scripts/cell_map.py map --out /out --sensing ideal live --trials 2  # 전체 1476회, 6 워커 약 6분
docker compose -f docker/compose.yaml run --rm -v "$OUT":/out test python3 scripts/cell_map.py report --out /out
```
- `report`가 `cellmap.png`, `cells.csv`, `REPORT.md`를 만든다. 같은 칸을 ROS 스택으로: `scripts/cell_map_ros.py --cell=x,y,yaw --trials n`(빌드 source 필요).

## 11. 실물 로봇 호스트

> 아직 실물에서 돌린 적이 없다. 순서와 확인 항목은 [HANDOFF 로드맵 A](HANDOFF.md#5-로드맵-a--실물-첫-구동-2일-목표).

**can0** (호스트에서 설정, 컨테이너에는 `NET_ADMIN`을 주지 않는다 — ARCHITECTURE §7):
```bash
sudo ip link set can0 up type can bitrate 1000000     # 1 Mbps (ARCHITECTURE §2, §7)
ip -details -statistics link show can0                # state ERROR-ACTIVE, bitrate 1000000
```
| 항목 | 값 | 근거 |
|---|---|---|
| 비트레이트 | 1 Mbps | ARCHITECTURE §2·§7, can_node 오류 메시지 |
| AK45 | 확장 ID, 명령 0x401–0x404, 피드백 0x2901–0x2904 | ARCHITECTURE §4 |
| STM32 | 표준 ID, 서보 명령 0x005, 압력 0x006(100 ms, 6바이트) | ARCHITECTURE §4, TODO #1 |
| USB-CAN 어댑터 종류·드라이버 | **TBD** | 문서에 없음 |
| `restart-ms`(bus-off 자동 복구) | **TBD** | 정하지 않음. 지금은 bus-off → `/can/status` ERROR → 잡기 중단 |
| `txqueuelen` | **TBD** | vcan0는 1000. can0는 정하지 않음 |
| 재부팅 후 유지 | **TBD** | 어댑터가 정해지면 §3과 같은 systemd 유닛(`type can bitrate 1000000`) |

- 확인: `docker compose -f docker/compose.yaml run --rm dev candump can0` → 모터 전원이 켜져 있으면 `can0  00002901   [8]  ...` 같은 AK45 피드백과 `can0  006   [6]  ...` 압력 프레임.
- can_node는 can0가 없거나 내려가 있으면 시작하지 않는다(종료 코드 1).

**카메라(RealSense D415, USB):**
- D415를 호스트의 **USB 3** 포트에 꽂는다(USB 2로 잡히면 컬러+뎁스 848×480×30이 안 나올 수 있다). `lsusb | grep 8086:0ad3`(D415), `ls /dev/video*`(커널 uvcvideo가 만든 노드 여럿).
- 이미지(`docker/Dockerfile`)에 `ros-jazzy-realsense2-camera` 4.59와 `ros-jazzy-librealsense2` 2.59가 있다. 이 librealsense2는 **커널 V4L2 백엔드**로 빌드돼 있다(RSUSB 아님) → 컨테이너에 `/dev/video*`(주번호 81)와 `/dev/bus/usb`(189)가 둘 다 있어야 한다.
- 컨테이너는 compose **`robot` 서비스**: dev와 같은 설정(`extends: dev`) + 호스트 `/dev` 바인드 + `device_cgroup_rules` `c 81:* rmw`, `c 189:* rmw`. 바인드라서 나중에 꽂거나 리셋으로 다시 잡힌 카메라의 노드도 보이고, cgroup 규칙은 그 두 종류만 연다(`privileged` 아님). profile `robot`이라 `docker compose up`이나 시뮬 작업(dev·sim)에는 장치가 가지 않는다.
- **udev 규칙**: 컨테이너는 root로 돌아서 필요 없다. 호스트에서 root가 아닌 사용자로 librealsense 도구를 쓸 때만 librealsense의 `99-realsense-libusb.rules`를 `/etc/udev/rules.d/`에 넣고 `sudo udevadm control --reload-rules && sudo udevadm trigger`.
- 컨테이너 안에서 장치 확인: `docker compose -f docker/compose.yaml run --rm robot rs-enumerate-devices -s` → `Intel RealSense D415`, 일련번호, 펌웨어, `USB Type 3.x` 한 줄(librealsense2 도구, 이미지에 있음).
- 꽂았는데도 드라이버가 `No RealSense devices were found!`를 계속 내면: USB 3 포트·케이블, `ls /dev/video*`(호스트), 그래도 안 되면 compose `robot`에 `privileged: true`를 임시로 넣어 본다(그러면 원인은 장치 권한이다).

- **USB 2로 잡히면**(`lsusb -t`에 480M, 2026-11-29 실물 D415가 그랬다): USB 2에서 D415는 848×480×30을 내놓지 않는다. 드라이버는 **실패하지 않고** `Given value, 848,480,30 is invalid`만 남긴 뒤 기본값 640×480@**15**로 연다(`robot.launch.py` 기본값이 그렇게 된다). USB 3 포트·케이블이 먼저이고, 그때까지는 `color_profile:=640,480,30 depth_profile:=640,480,30`. `camera_check`(아래)가 실제로 열린 프로필을 알려 준다.

**카메라만 확인** (`camera.launch.py` + `camera_check`, CAN·모터 없음):

장착 자세를 아직 모를 때의 확인이다. `camera.launch.py`는 RealSense 드라이버 + robot_state_publisher(TF) + vision_node만 띄운다. can_node·장치 노드·init·robot service는 없다. `robot.launch.py`(또는 웹의 스택 켜기)와 **같이 띄우지 않는다**(드라이버 둘이 장치를 다툰다).
```bash
mkdir -p /tmp/camera
P="color_profile:=640,480,30 depth_profile:=640,480,30"      # USB 2. USB 3이면 P=""
docker compose -f docker/compose.yaml run --rm robot bash -c \
  "source /build/install/setup.bash && ros2 launch jax_bringup camera.launch.py $P"
# 다른 창 (같은 프로필을 camera_check에도; USB 3이면 두 --*-profile을 뺀다)
docker compose -f docker/compose.yaml run --rm -v /tmp/camera:/out robot bash -c \
  "source /build/install/setup.bash && ros2 run jax_vision camera_check --out /out --png \
   --color-profile 640,480,30 --depth-profile 640,480,30"
```
- `camera_check`는 읽기만 한다: 10 s(`--duration`) 동안 받아서 표를 찍고 `--out`에 `camera_check.json`(`--png`면 주석 단 영상 한 장, `--npz`면 그 프레임의 원본 컬러·뎁스·K)을 남긴다. 종료 코드 0 = 필수 항목이 모두 PASS/WARN, 1 = 아님. 마커 ID·사전·크기: `--marker-id`, `--marker-dictionary`, `--marker-size`(런치의 `marker_id:=`·`marker_dictionary:=`와 같게). 컨테이너의 SHM 프로필(`JAX_SHM_PROFILES_FILE`)을 vision_node처럼 스스로 고른다: UDP 기본 프로필이나 프로필 없이 재면 프레임이 빠져 **카메라가 아니라 전송을 재게 된다**.
- 항목: 장치(모델·일련번호·펌웨어·IMU 유무), USB(2면 WARN), 요청한 프로필과 열린 프로필(다르면 WARN), 컬러·정렬 뎁스·camera_info·짝의 주기(≥ 25 Hz, 도착 간격 p95·최대), 크기, 인코딩, `frame_id`, K, 왜곡, 뎁스 비율·거리 범위, 마커(검출률, px, 보는 각도, 뎁스 비율, 카메라 좌표 중심, 뎁스로 잰 변 길이, 책상 평면 위 높이), 기울기, `/vision/cube`(참고).
- **장착 자세가 필요 없다**: 마커는 카메라 좌표와 뎁스의 책상 평면으로만 판정한다. `/vision/cube`는 TF(임시 장착 자세)를 거친 높이·범위 문턱 때문에 마커가 완벽히 보여도 `valid=false`일 수 있어 합격 기준이 아니다. 그 줄에는 vision_node가 남긴 거부 이유(`/rosout`)를 그대로 옮긴다: "marker too high …"면 **노드가 마커를 알아본 것**이고, 아무 말이 없으면 못 본 것이다.
- 설정한 ID가 안 보이면 흔한 사전 10개를 훑어 무엇이 보이는지 쓴다(`configured ID 0 not seen, ID 1 of DICT_4X4_50 seen instead`). 몇 프레임에만 나온 것은 "likely a false decode"(포스터 같은 무늬)다.
- `marker height`는 큐브 윗면(책상 위 50 mm ± 10 mm)을 기대한다. 마커 종이를 책상에 놓았으면 `--marker-height 0`.

**카메라 기울기** (`camera_check`의 `tilt` 줄, `jax_vision.tilt`) — **값이 어디서 오는가**:

| 값 | 출처 | 조건·한계 |
|---|---|---|
| 피치·롤 | **정렬 뎁스의 책상 평면**(RANSAC + 최소제곱). IMU가 아니다 | 책상이 수평이라고 본다. 벽도 평면이라서 마커가 그 평면 위 기대 높이(50 mm ± 10 mm)에 있을 때만 책상으로 친다. 아니면 N/A |
| 책상 위 카메라 높이 | 같은 평면 | 뎁스 배율·내부 파라미터를 따른다 |
| IMU | **없음**. D415에는 IMU가 없다(`tilt (imu)`는 늘 N/A) | IMU가 있는 기종이어도 camera_check는 읽지 않는다. 드라이버 4.59는 `publish_tf: false`(우리 설정)면 `~/extrinsics/depth_to_accel`을 채우지 않으므로, IMU를 쓰려면 그것부터 풀어야 한다(추측 금지) |
| yaw, x, y, z | **재지 않는다**(평면으로는 알 수 없다) | 출력 줄은 지금 TF의 값을 그대로 둔다 |

- 끝에 나오는 `export JAX_XACRO_ARGS="camera_mount:=custom …"`은 **지금 TF의 위치와 yaw + 잰 피치·롤**이다. 실행 중에 적용하는 것은 없다: 사람이 보고 export한 뒤 다시 띄운다. 이 줄로 만든 모델의 기울기가 잰 값과 0.1° 안인지는 `jax_vision/test/test_tilt.py`가 확인한다.
- **손에 든 카메라의 기울기는 장착 보정이 아니다.** 재는 동안 움직였으면(퍼짐 > 0.5°) 줄을 내지 않는다. TF와 2° 넘게 다르면 `tilt vs TF`가 WARN이다. 지금 TF는 실물에 없는 임시 자리(TODO #3)라서 **차이가 나는 것이 정상**이다(합격 조건이 아님).

**스택:**
```bash
docker compose -f docker/compose.yaml run --rm robot bash -c \
  "source /build/install/setup.bash && ros2 launch jax_bringup robot.launch.py rviz:=true"
```
`robot.launch.py`는 `sim.launch.py`와 같은 노드 + **RealSense 드라이버**(`realsense2_camera_node`)를 띄운다. 인자:

| 인자 | 기본 | 뜻 |
|---|---|---|
| `camera` | `true` | `false`면 드라이버 없이(잡기는 `cube_source: manual`) |
| `color_profile` | `848,480,30` | 컬러 너비,높이,fps. `1280,720,30`이면 마커가 약 1.5배(vision_node는 `camera_info`의 K를 쓴다). 정렬 뎁스는 컬러 크기를 따른다. USB 2에서는 `640,480,30` |
| `depth_profile` | `848,480,30` | 뎁스 너비,높이,fps. USB 2에서는 `640,480,30` |
| `marker_id`, `marker_dictionary` | `0`, `DICT_4X4_50` | vision_node가 찾는 마커(`vision.launch.py` 인자라 `sim`·`robot`·`camera` 런치에 모두 통한다; TODO #12) |
| `can_interface` | `can0` | `vcan0`이면 로봇 없이 시험 삼아 |
| `xacro_args` | env `JAX_XACRO_ARGS` | 카메라 장착 자세(아래). 보통은 env로 준다 |
| `rviz` | `false` | RViz2 |

- 드라이버 설정: 토픽 `/camera/camera/color/{image_raw,camera_info}`, `/camera/camera/aligned_depth_to_color/{image_raw,camera_info}`(namespace·이름 `camera`, 시뮬과 같음), `align_depth.enable: true`, `publish_tf: false`(프레임은 URDF의 `sensor_d415 name="camera"`를 robot_state_publisher가 낸다; 드라이버의 frame id도 `camera_color_optical_frame`), SHM DDS 프로필(`JAX_SHM_PROFILES_FILE`, vision_node와 같이; ARCHITECTURE §7.1).
- **카메라가 없을 때**: 드라이버는 장치를 기다리며 `No RealSense devices were found!`를 내고, 나머지 스택은 그대로 돈다(꽂으면 그때 잡는다).
- 확인(카메라 있음): `ros2 topic hz /camera/camera/color/image_raw` ≈ 30 Hz, `ros2 topic echo --once /camera/camera/color/camera_info sensor_msgs/msg/CameraInfo` → `frame_id: camera_color_optical_frame`, `k`가 장치의 값(848×480이면 fx ≈ 600–620), `ros2 topic echo --once /camera/camera/aligned_depth_to_color/image_raw sensor_msgs/msg/Image --field header`.

**카메라 장착 자세: `JAX_XACRO_ARGS` 하나** (`jax_common.xacro_args`):
```bash
# 실물 홀더, 잰 각도(광축이 수평 아래로 55°)
export JAX_XACRO_ARGS="camera_mount:=holder camera_pitch_deg:=55"
# 또는 임의 자리: D415 원점(케이스 아래 나사면, x 앞·y 왼쪽·z 위)을 camera_parent 링크 안에
# export JAX_XACRO_ARGS="camera_mount:=custom camera_parent:=base_link camera_xyz:=-0.237 -0.036 1.332 camera_rpy:=0 0.96 -1.571"
docker compose -f docker/compose.yaml run --rm robot bash -c \
  "source /build/install/setup.bash && ros2 launch jax_bringup robot.launch.py"
docker compose -f docker/compose.yaml up web       # 다른 창, 같은 env: 3D 화면도 같은 자리
```
- 이 env를 읽는 곳: `description.launch.py`(robot_state_publisher → TF → vision_node·RViz), sim_node(그리는 카메라와 홀더), web_node(`/robot.urdf`). compose가 dev·robot·sim·web 서비스에 넘기므로 **compose를 부르는 셸에 export**하면 모두 같은 자리를 쓴다. 비우면 모델 기본값(임시 머리 자리).
- 형식이 틀리거나(`camera_mount=holder`) 모델에 없는 인자 이름이면 거부한다: 런치가 멈추고, sim_node는 종료, web_node는 `/robot.urdf`가 500. 조용히 기본값으로 가지 않는다.
- 장착 인자는 **프레임만 옮긴다**. 실물의 내부 파라미터(fx, fy, cx, cy)는 드라이버 `camera_info`(장치에 저장된 보정값)이고 vision_node가 그것을 쓴다.
- 런치 인자 `xacro_args:=...`는 한 번 보기용이다: 그때 sim_node·web_node는 env를 따른다. sim_node 파라미터(`camera_pitch_deg` 등)도 env 위에 덮어쓰며, env와 다르면 경고한다.
- 확인: `ros2 run tf2_ros tf2_echo base_link camera_color_optical_frame`, 시뮬은 `/sim/status`의 `camera_xyz`·`camera_rot`(그리는 카메라, base_link 기준).

### 11.1 웹 하나로 실물 돌리기 (이 PC 네이티브, Docker 없이)

빌드(`colcon build`)가 끝난 뒤 터미널에서 한 번:

```bash
scripts/web.sh                     # web_node (http://localhost:8080). 이미 켜져 있으면 주소만 알려 줌
scripts/web.sh --autostart on      # 로그인하면 자동으로 켜짐 (끄기: --autostart off; 로그 ~/.ros/jax_web/web.log)
```

나머지는 브라우저의 **제어** 탭에서:

1. **can0 올리기**: 1 Mbit/s·txqueuelen 1000. 비밀번호 창(pkexec)이 뜬다. 손으로 올려 txqueuelen이 10이면 버튼이 "txqueuelen 1000 으로"가 된다.
2. **스택 켜기**: `robot.launch.py`의 노드 10개(can_node, TF, 카메라, vision, ak45·finger·servo, init·robot service, joint_states)를 띄운다. 노드마다 초록/빨강으로 보인다. **can0이 꺼진 채로 켜면 can_node만 바로 죽는다**: can0을 올린 뒤 **다시 켜기**. 터미널에서 띄운 스택도 여기서 끄거나 다시 켤 수 있다(Ctrl-C처럼).
3. **Init**: 팔을 늘어뜨린 자세로. 카메라 장착 위치(§11 `JAX_XACRO_ARGS`)를 아직 안 정해 `table not seen`이 나면 "책상 높이 확인 건너뛰기"를 켜고 다시. AK45가 "정상 (armed)"이 되면 수동 제어·잡기가 된다.

- web_node를 꺼도 스택은 계속 돈다(끄면 can_node가 멈춰 팔이 떨어지므로). 다시 켠 web_node가 그 스택을 찾는다.
- 자동 켜기는 셸 설정을 읽지 않는다: `ROS_DOMAIN_ID`·`JAX_XACRO_ARGS`는 `~/.config/jax/web.env`에 `export ...`로 둔다.
- 스택을 터미널에서 직접 띄울 때는 venv(onnxruntime 등)가 `PYTHONPATH`에 있어야 한다: 없으면 robot_service가 `No module named 'onnxruntime'`으로 죽는다. 페이지에서 켜면 `scripts/web.sh`가 넣어 둔 환경을 쓴다.
