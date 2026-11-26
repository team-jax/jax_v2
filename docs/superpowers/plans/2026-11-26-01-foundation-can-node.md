# 계획 1: 기반 + can_node Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 도커 개발 환경, 공용 메시지 패키지 `jax_interfaces`, 그리고 SocketCAN을 유일하게 소유하는 안정성 우선 `can_node`(C++)를 만들어 vcan0에서 검증한다.

**Architecture:** `can_node`는 순수 C++ 세 부분(프로토콜 인코딩/디코딩, AK45 안전 판단 `Ak45Guard`, poll 기반 `SocketCan`)과 이를 ROS 토픽·서비스에 잇는 노드로 나눈다. 앞의 세 부분은 ROS 없이 gtest로, 노드는 vcan0 위의 가짜 AK45(python-can)와 pytest로 시험한다. 모든 명령은 **모터 기준 각도(°)**다. 프리셋·로봇 각도는 이 계획에 없다(계획 2).

**Tech Stack:** ROS 2 Jazzy (`ros:jazzy-ros-base`), C++17, ament_cmake, ament_cmake_gtest, Linux SocketCAN, Python 3.12, pytest, python-can, rclpy.

**Spec:** `docs/ARCHITECTURE.md` (§2.1, §3, §4, §5.1, §7, §8, §9), `docs/TODO.md`

### 전체 로드맵 (이 문서는 1번)

| # | 계획 | 결과물 |
|---|---|---|
| **1** | **기반 + can_node** | 도커, `jax_interfaces`, `jax_can/can_node` |
| 2 | 장치 노드 | `jax_devices`: ak45_node, finger_node, servo_node, `config/joints.yaml` |
| 3 | init_service | 프리셋 측정 → set_preset → `/can/arm` |
| 4 | jax_policy | ROS 없는 체인·조회표·관측·정책·순운동학/IK (모델 README 7–8절) |
| 5 | robot_service | `/robot/grasp` 액션, 60 Hz 루프 |
| 6 | vision_node | RealSense 큐브 검출 |

## Global Constraints

- ROS 2 Jazzy, 기반 이미지 `ros:jazzy-ros-base`. C++17. 빌드 산출물(build/install/log)은 레포 밖 도커 볼륨 `/build`에 둔다.
- CAN 인터페이스 이름은 파라미터 `can_interface`(기본 `can0`). v1처럼 컴파일 타임 상수로 두지 않는다.
- 송신 허용: 확장 0x401–0x404(AK45 위치 모드 4), 표준 0x005(서보)만. 수신: 확장 0x2901–0x2904, 표준 0x006만(커널 필터).
- AK45 각도 인코딩: `int32 = std::lround(deg × 10000.0)`, 빅엔디언, **double로 계산**. 허용 |deg| ≤ 360.0.
- 서보 인코딩: `[id][x10 >> 8][x10 & 0xFF]`, `x10 = std::lround(deg × 10.0)`, id 0–9, x10 0–1800.
- 범위 밖·NaN·모르는 id·배열 길이 불일치·중복 id가 하나라도 있으면 **메시지 전체를 거부**한다. 자르지 않는다.
- Current Brake 0A(힘 풀기)는 어디서도 보내지 않는다. 비상정지 = 새 명령 거부 + 마지막 AK45 목표 계속 재송신.
- 위치 명령은 `/can/arm` 전에는 보내지 않는다(AK45·서보 모두).
- AK45 피드백 감시 200 ms, 온도 상한 60 ℃(한 번 걸리면 재시작 전까지 유지), 재송신 10 Hz.
- 종료 신호에 피드백이 없어도 2 s 안에 끝난다(수신은 `poll` 100 ms 타임아웃).
- 커밋 메시지 끝에 `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`.

## Review Focus

1. **피드백이 끊겼다 다시 들어오는 AK45**(전원이 껐다 켜진 경우 영점이 바뀜) → 저장된 옛 목표를 재송신하면 안 된다. 그 모터는 다시 `/can/arm` 전까지 막힌다(Task 3 `test_feedback_gap_requires_rearm`).
2. **배열 길이가 다르거나 id가 중복된 명령** → 메시지 전체 거부, 프레임 0개(Task 5 시험 5).
3. **can0가 없거나 내려가 있을 때 시작** → 이유를 로그로 남기고 종료 코드 ≠ 0(Task 4 `OpenMissingInterfaceFails`, Task 5 시험 9).
4. **모터 전원이 꺼져 버스가 조용한 상태에서 Ctrl+C** → 2 s 안에 종료(v1은 멈췄음, Task 5 시험 10).
5. **NaN·inf 각도** → 프레임을 만들지 않음(Task 2 `RejectsNonFinite`).

---

## 파일 구조

```
.gitignore
docker/Dockerfile                 이미지 jax:jazzy
docker/compose.yaml               dev(호스트 네트워크, 실물) / test(자체 네트워크 + NET_ADMIN, vcan0)
scripts/build.sh                  colcon build (빌드 산출물 /build)
scripts/test.sh                   vcan0 생성 → build → colcon test → 결과 출력
src/jax_interfaces/               ament_cmake, msg 4개
  msg/MotorCommand.msg
  msg/CommandResult.msg
  msg/Ak45Feedback.msg
  msg/PressureRaw.msg
src/jax_can/                      ament_cmake
  include/jax_can/protocol.hpp    Frame, 인코딩·디코딩 (ROS 없음)
  src/protocol.cpp
  include/jax_can/ak45_guard.hpp  무장·비상정지·감시·온도 래치·목표 저장 (ROS 없음)
  src/ak45_guard.cpp
  include/jax_can/socket_can.hpp  RAII 소켓, 필터, poll 수신, 논블로킹 송신, 에러 프레임
  src/socket_can.cpp
  src/can_node.cpp                rclcpp 노드 + main
  launch/can.launch.py
  test/test_protocol.cpp          gtest
  test/test_ak45_guard.cpp        gtest
  test/test_socket_can.cpp        gtest (vcan0 없으면 SKIP)
  test/test_can_node_vcan.py      pytest + python-can 가짜 AK45
```

---

### Task 1: 도커 환경 + `jax_interfaces`

**Files:**
- Create: `.gitignore`, `docker/Dockerfile`, `docker/compose.yaml`, `scripts/build.sh`, `scripts/test.sh`
- Create: `src/jax_interfaces/{package.xml,CMakeLists.txt}`, `src/jax_interfaces/msg/{MotorCommand,CommandResult,Ak45Feedback,PressureRaw}.msg`
- Modify: `docs/ARCHITECTURE.md` §5.1 표, §6 (아래 인터페이스 변경 반영)

**Interfaces:**
- Produces (메시지, 이후 모든 계획이 사용):

```
# MotorCommand.msg — 모터 기준 각도 명령. header.stamp가 명령을 식별한다(CommandResult로 되돌아옴)
std_msgs/Header header
uint8[] id
float64[] angle_deg

# CommandResult.msg — can_node가 MotorCommand마다 1개 발행
std_msgs/Header header      # MotorCommand의 header 그대로
string target               # "ak45" | "servo"
bool accepted               # 메시지 형식·범위 검사 통과 여부
uint8[] sent_id             # 실제로 버스에 쓴 id
string reason               # 거부 이유 또는 막힌 id와 이유 ("" 이면 전부 송신)

# Ak45Feedback.msg — 4개 모터 최신값 묶음
std_msgs/Header header
uint8[] id
float64[] position_deg
float64[] speed_erpm
float64[] current_a
int8[] temperature_c
uint8[] error
float64[] age_s             # 마지막 피드백 뒤 경과 시간, 한 번도 없으면 inf
bool[] commandable          # Ak45Guard::check 결과가 None인지

# PressureRaw.msg — 0x006 데이터 그대로 (배치는 TODO #1, finger_node가 해석)
std_msgs/Header header
uint8[] data
```

- 스펙 변경(문서에 반영): 압력은 `can_node`가 해석하지 않고 원시 바이트(`/can/pressure_raw`)로 넘긴다. `/can/arm`은 `std_srvs/Trigger`(해제 기능 없음, 실수로 팔이 떨어지는 것을 막음). 송신 결과 토픽 `/can/command_result` 추가.

- [ ] **Step 1: 지금까지의 문서를 먼저 커밋**

```bash
git add docs/ARCHITECTURE.md docs/TODO.md models/robot_v3 docs/superpowers/plans
git commit -m "docs: v2 architecture, TODO, plan 1; import robot_v3 URDF from JaxIsaacLab"
```

- [ ] **Step 2: `docker/Dockerfile` 작성**

`FROM ros:jazzy-ros-base`, apt: `iproute2 can-utils python3-can python3-pytest ros-jazzy-ament-cmake-gtest`. `ENTRYPOINT`은 기반 이미지 그대로(`/ros_entrypoint.sh`).

- [ ] **Step 3: `docker/compose.yaml` 작성**

서비스 `dev`: `build: {context: .., dockerfile: docker/Dockerfile}`, `image: jax:jazzy`, `network_mode: host`, 볼륨 `..:/ws`, `jax_build:/build`, `working_dir: /ws`. 서비스 `test`: 같은 이미지·볼륨, `cap_add: [NET_ADMIN]`, 기본 네트워크(호스트 아님). 볼륨 `jax_build` 선언.

- [ ] **Step 4: `scripts/build.sh`, `scripts/test.sh` 작성**

`build.sh`: `source /opt/ros/jazzy/setup.bash && colcon build --base-paths /ws/src --build-base /build/build --install-base /build/install --cmake-args -DCMAKE_BUILD_TYPE=RelWithDebInfo "$@"`.
`test.sh`: `ip link show vcan0 || (ip link add dev vcan0 type vcan && ip link set up vcan0)` → `build.sh` → `source /build/install/setup.bash` → `colcon test --build-base /build/build --install-base /build/install --test-result-base /build/test_results --event-handlers console_direct+ "$@"` → `colcon test-result --test-result-base /build/test_results --verbose` (이 명령의 종료 코드로 끝남). 두 스크립트 `set -euo pipefail`, 실행 권한.

- [ ] **Step 5: `.gitignore`** — `build/ install/ log/ __pycache__/ *.pyc`

- [ ] **Step 6: `jax_interfaces` 패키지 작성** — `rosidl_generate_interfaces(${PROJECT_NAME} msg/... DEPENDENCIES std_msgs)`, package.xml에 `rosidl_default_generators`(buildtool), `rosidl_default_runtime`(exec), `std_msgs`, `<member_of_group>rosidl_interface_packages</member_of_group>`.

- [ ] **Step 7: 빌드와 메시지 확인**

Run: `docker compose -f docker/compose.yaml build && docker compose -f docker/compose.yaml run --rm test bash -c "scripts/build.sh && source /build/install/setup.bash && ros2 interface show jax_interfaces/msg/CommandResult"`
Expected: 빌드 성공, 출력에 `uint8[] sent_id`와 `bool accepted`.

- [ ] **Step 8: ARCHITECTURE.md 갱신** — §5.1 표: `/can/pressure` → `/can/pressure_raw` (`PressureRaw`), `/can/arm` → `std_srvs/Trigger`, 행 추가 `/can/command_result` (`CommandResult`, → robot_service·장치 노드). §6 메시지 정의를 위 4개로 교체(CubeState·srv·action은 "계획 3–6에서 정의"로 표시).

- [ ] **Step 9: Commit**

```bash
git add .gitignore docker scripts src/jax_interfaces docs/ARCHITECTURE.md
git commit -m "feat: docker dev/test environment and jax_interfaces messages"
```

---

### Task 2: CAN 프로토콜 (순수 C++)

**Files:**
- Create: `src/jax_can/{package.xml,CMakeLists.txt}`, `src/jax_can/include/jax_can/protocol.hpp`, `src/jax_can/src/protocol.cpp`
- Test: `src/jax_can/test/test_protocol.cpp`

**Interfaces:**
- Produces (namespace `jax_can`):

```cpp
struct Frame { uint32_t id; bool extended; uint8_t len; std::array<uint8_t, 8> data{}; };
std::string to_string(const Frame& f);   // cansend 표기: 확장 "%08X#..", 표준 "%03X#..", 데이터 대문자 hex
inline constexpr std::array<uint8_t, 4> kAk45Ids{1, 2, 3, 4};
inline constexpr double kAk45MaxAbsDeg = 360.0;
inline constexpr uint8_t kServoCount = 10;
inline constexpr uint32_t kServoStdId = 0x005, kPressureStdId = 0x006;
inline constexpr uint32_t kAk45PosMode = 4, kAk45FeedbackFunc = 0x29;
std::optional<Frame> ak45_position_frame(uint8_t id, double deg);
std::optional<Frame> servo_frame(uint8_t id, double deg);
struct Ak45Feedback { uint8_t id; double position_deg; double speed_erpm; double current_a; int8_t temperature_c; uint8_t error; };
std::optional<Ak45Feedback> parse_ak45_feedback(const Frame& f);
std::optional<std::vector<uint8_t>> parse_pressure_raw(const Frame& f);
bool is_ak45_id(uint8_t id);
```

- [ ] **Step 1: 패키지 뼈대** — CMake: 라이브러리 `jax_can_core`(protocol.cpp, 이후 ak45_guard.cpp, socket_can.cpp 추가), `-Wall -Wextra -Wpedantic -Werror`, `ament_add_gtest(test_protocol test/test_protocol.cpp)` → `jax_can_core` 링크. package.xml: `ament_cmake`, `ament_cmake_gtest`(test_depend).

- [ ] **Step 2: 실패하는 시험 작성** (`test/test_protocol.cpp`)

```cpp
TEST(Ak45Encode, UserExamplesAndV1Bug) {
  EXPECT_EQ(to_string(*ak45_position_frame(1, 90.0)), "00000401#000DBBA0");   // 사용자 예시
  EXPECT_EQ(to_string(*ak45_position_frame(1, 10.0)), "00000401#000186A0");   // v1은 0001868D(float 버림)
  EXPECT_EQ(to_string(*ak45_position_frame(4, -10.0)), "00000404#FFFE7960");
  EXPECT_EQ(to_string(*ak45_position_frame(2, 360.0)), "00000402#0036EE80");
  EXPECT_TRUE(ak45_position_frame(1, 90.0)->extended);
}
TEST(Ak45Encode, RejectsOutOfRangeAndUnknownId) {
  EXPECT_FALSE(ak45_position_frame(2, 360.01));
  EXPECT_FALSE(ak45_position_frame(2, -360.01));
  EXPECT_FALSE(ak45_position_frame(0, 0.0));
  EXPECT_FALSE(ak45_position_frame(5, 0.0));
}
TEST(Ak45Encode, RejectsNonFinite) {
  EXPECT_FALSE(ak45_position_frame(1, std::nan("")));
  EXPECT_FALSE(ak45_position_frame(1, INFINITY));
  EXPECT_FALSE(servo_frame(1, std::nan("")));
}
TEST(ServoEncode, UserExamples) {
  EXPECT_EQ(to_string(*servo_frame(3, 80.0)), "005#030320");                  // 사용자 예시
  EXPECT_EQ(to_string(*servo_frame(9, 90.0)), "005#090384");
  EXPECT_EQ(to_string(*servo_frame(0, 0.0)), "005#000000");
  EXPECT_EQ(to_string(*servo_frame(9, 180.0)), "005#090708");
  EXPECT_EQ(to_string(*servo_frame(9, -0.04)), "005#090000");                 // 반올림하면 0
  EXPECT_FALSE(servo_frame(9, 180.1));
  EXPECT_FALSE(servo_frame(1, -0.1));
  EXPECT_FALSE(servo_frame(10, 90.0));
  EXPECT_FALSE(servo_frame(3, 80.0)->extended);
}
TEST(Ak45Feedback, ParsesV1MeasuredFrames) {
  Frame f{0x2902, true, 8, {0x01, 0x2B, 0x00, 0x00, 0x00, 0x00, 0x35, 0x00}};  // FINDINGS.md 실측
  auto s = parse_ak45_feedback(f);
  ASSERT_TRUE(s); EXPECT_EQ(s->id, 2); EXPECT_NEAR(s->position_deg, 29.9, 1e-9);
  EXPECT_EQ(s->temperature_c, 53); EXPECT_EQ(s->error, 0);
  Frame g{0x2901, true, 8, {0xFF, 0x9E, 0xFF, 0xF6, 0x00, 0x0D, 0x1A, 0x02}};
  auto t = parse_ak45_feedback(g);
  EXPECT_NEAR(t->position_deg, -9.8, 1e-9); EXPECT_NEAR(t->speed_erpm, -100.0, 1e-9);
  EXPECT_NEAR(t->current_a, 0.13, 1e-9); EXPECT_EQ(t->temperature_c, 26); EXPECT_EQ(t->error, 2);
}
TEST(Ak45Feedback, RejectsOtherFrames) {
  EXPECT_FALSE(parse_ak45_feedback({0x2902, false, 8, {}}));   // 표준 프레임
  EXPECT_FALSE(parse_ak45_feedback({0x2802, true, 8, {}}));    // 다른 기능 코드
  EXPECT_FALSE(parse_ak45_feedback({0x2905, true, 8, {}}));    // 모르는 모터
  EXPECT_FALSE(parse_ak45_feedback({0x2902, true, 7, {}}));    // 길이 부족
}
TEST(Pressure, RawPassThrough) {
  auto p = parse_pressure_raw({0x006, false, 6, {1, 2, 3, 4, 5, 6}});
  ASSERT_TRUE(p); EXPECT_EQ(*p, (std::vector<uint8_t>{1, 2, 3, 4, 5, 6}));
  EXPECT_FALSE(parse_pressure_raw({0x006, true, 6, {}}));
  EXPECT_FALSE(parse_pressure_raw({0x005, false, 6, {}}));
}
```

- [ ] **Step 3: 실패 확인** — Run: `docker compose -f docker/compose.yaml run --rm test scripts/test.sh --packages-select jax_can` / Expected: 컴파일 실패(`protocol.hpp` 없음).

- [ ] **Step 4: `protocol.hpp/.cpp` 구현** — 위 시그니처. 인코딩은 Global Constraints의 식. 피드백 디코딩: int16 빅엔디언 위치 ×0.1, 속도 ×10, 전류 ×0.01, data[6] int8 온도, data[7] 에러. 길이 `len < 8`이면 nullopt.

- [ ] **Step 5: 통과 확인** — 같은 명령 / Expected: `test_protocol` 7개 PASS.

- [ ] **Step 6: Commit** — `git add src/jax_can && git commit -m "feat(jax_can): AK45/servo frame encoding and feedback parsing"`

---

### Task 3: `Ak45Guard` (명령 허용 판단, 순수 C++)

**Files:**
- Create: `src/jax_can/include/jax_can/ak45_guard.hpp`, `src/jax_can/src/ak45_guard.cpp`
- Test: `src/jax_can/test/test_ak45_guard.cpp`

**Interfaces:**
- Consumes: `Ak45Feedback`, `is_ak45_id` (Task 2)
- Produces:

```cpp
using Clock = std::chrono::steady_clock;
enum class Block { None, NotArmed, EStop, NoFeedback, NeedsRearm, MotorError, OverTemp };
const char* to_string(Block b);
class Ak45Guard {
 public:
  Ak45Guard(std::chrono::milliseconds feedback_timeout, int max_temperature_c);
  void on_feedback(const Ak45Feedback& fb, Clock::time_point now);
  void arm();                                   // armed=true, estop=false, NeedsRearm 해제. 목표는 유지
  void estop();                                 // estop=true. 목표 유지(재송신 계속)
  bool armed() const;  bool estopped() const;
  Block check(uint8_t id, Clock::time_point now) const;       // 새 명령용: NotArmed, EStop 먼저 본다
  Block check_hold(uint8_t id, Clock::time_point now) const;  // 재송신용: EStop은 무시
  void set_target(uint8_t id, double deg);
  std::optional<double> target(uint8_t id) const;
  std::optional<Ak45Feedback> last(uint8_t id) const;
  double age_s(uint8_t id, Clock::time_point now) const;     // 피드백 없으면 inf
};
```

규칙: `check_hold` 순서 = NotArmed → NoFeedback(마지막 피드백이 timeout 이상 지남 또는 없음) → NeedsRearm → MotorError(error≠0) → OverTemp(래치). **피드백이 timeout 넘게 끊겼다가 다시 오면** 그 모터에 NeedsRearm을 래치하고 저장된 목표를 지운다(전원이 다시 켜졌으면 영점이 달라짐). 온도 ≥ max면 OverTemp 래치(재시작 전까지). 클래스 내부 상태는 하나의 `std::mutex`로 보호한다(수신 스레드와 ROS 콜백이 같이 부름).

- [ ] **Step 1: 실패하는 시험 작성** — `t0 = Clock::time_point{}`, `ms(n)` 헬퍼, `fb(id, temp=30, err=0)` 헬퍼. `Ak45Guard g{200ms, 60}`.

```cpp
TEST(Guard, NotArmedFirst)           { g.on_feedback(fb(1), t0); EXPECT_EQ(g.check(1, t0), Block::NotArmed); }
TEST(Guard, NoFeedbackAfterArm)      { g.arm(); EXPECT_EQ(g.check(1, t0), Block::NoFeedback); }
TEST(Guard, FreshFeedbackAllows)     { g.arm(); g.on_feedback(fb(1), t0); EXPECT_EQ(g.check(1, t0 + ms(199)), Block::None);
                                       EXPECT_EQ(g.check(1, t0 + ms(200)), Block::NoFeedback); }
TEST(Guard, MotorErrorBlocks)        { g.arm(); g.on_feedback(fb(1, 30, 2), t0); EXPECT_EQ(g.check(1, t0), Block::MotorError); }
TEST(Guard, OverTempLatches)         { g.arm(); g.on_feedback(fb(1, 60), t0); g.on_feedback(fb(1, 40), t0 + ms(20));
                                       EXPECT_EQ(g.check(1, t0 + ms(20)), Block::OverTemp); g.arm();
                                       EXPECT_EQ(g.check(1, t0 + ms(20)), Block::OverTemp); }
TEST(Guard, EStopBlocksNewButKeepsHold) { g.arm(); g.on_feedback(fb(1), t0); g.set_target(1, 10.0); g.estop();
                                       EXPECT_EQ(g.check(1, t0), Block::EStop); EXPECT_EQ(g.check_hold(1, t0), Block::None);
                                       EXPECT_EQ(*g.target(1), 10.0); g.arm(); EXPECT_EQ(g.check(1, t0), Block::None);
                                       EXPECT_EQ(*g.target(1), 10.0); }
TEST(Guard, FeedbackGapRequiresRearm) { g.arm(); g.on_feedback(fb(1), t0); g.set_target(1, 10.0);
                                       g.on_feedback(fb(1), t0 + ms(500));       // 끊겼다가 다시 옴
                                       EXPECT_EQ(g.check_hold(1, t0 + ms(500)), Block::NeedsRearm);
                                       EXPECT_FALSE(g.target(1)); g.arm();
                                       EXPECT_EQ(g.check(1, t0 + ms(500)), Block::None); }
TEST(Guard, MotorsIndependent)       { g.arm(); g.on_feedback(fb(1), t0); g.on_feedback(fb(2, 30, 1), t0);
                                       EXPECT_EQ(g.check(1, t0), Block::None); EXPECT_EQ(g.check(2, t0), Block::MotorError); }
TEST(Guard, AgeInfWithoutFeedback)   { EXPECT_TRUE(std::isinf(g.age_s(3, t0))); }
```

- [ ] **Step 2: 실패 확인** — `scripts/test.sh --packages-select jax_can` / Expected: 컴파일 실패.
- [ ] **Step 3: 구현** — 상태는 `std::array<Slot, 4>`(id 1–4 → 인덱스 0–3). CMake에 `ak45_guard.cpp`와 `ament_add_gtest(test_ak45_guard ...)` 추가.
- [ ] **Step 4: 통과 확인** — Expected: `test_ak45_guard` 9개 PASS, `test_protocol` 그대로 PASS.
- [ ] **Step 5: Commit** — `git commit -m "feat(jax_can): Ak45Guard arm/estop/watchdog/overtemp/rearm-after-gap"`

---

### Task 4: `SocketCan` (poll 기반 소켓)

**Files:**
- Create: `src/jax_can/include/jax_can/socket_can.hpp`, `src/jax_can/src/socket_can.cpp`
- Test: `src/jax_can/test/test_socket_can.cpp`

**Interfaces:**
- Consumes: `Frame` (Task 2)
- Produces:

```cpp
enum class BusState { Active, Warning, Passive, BusOff };
struct BusCounters { uint64_t tx_ok = 0, tx_dropped = 0, rx_frames = 0, err_frames = 0, ack_errors = 0, bus_off = 0; BusState state = BusState::Active; };
const char* to_string(BusState s);
class SocketCan {
 public:
  static std::unique_ptr<SocketCan> open(const std::string& iface, std::string* error);
  ~SocketCan();
  bool send(const Frame& f);                                        // 논블로킹. EAGAIN/ENOBUFS면 false, tx_dropped++
  std::optional<Frame> receive(std::chrono::milliseconds timeout);  // poll. 에러 프레임은 카운터만 갱신하고 nullopt
  BusCounters counters() const;
};
```

열기: `socket(PF_CAN, SOCK_RAW, CAN_RAW)`, `O_NONBLOCK`, `CAN_RAW_FILTER` 두 개 — `{0x00002900 | CAN_EFF_FLAG, (CAN_EFF_MASK & ~0xFFu) | CAN_EFF_FLAG}`, `{kPressureStdId, CAN_SFF_MASK | CAN_EFF_FLAG}`; `CAN_RAW_ERR_FILTER` = TX_TIMEOUT|LOSTARB|CRTL|PROT|TRX|ACK|BUSOFF|BUSERROR|RESTARTED. 인터페이스가 없으면 `*error`에 `"<iface>: <strerror>"`를 넣고 nullptr. 피드백 0x2905–0x29FF는 필터를 통과하지만 `parse_ak45_feedback`이 버린다. 에러 프레임 상태 전이는 v1 `ak45_can` `handle_error_frame`과 같다.

- [ ] **Step 1: 실패하는 시험 작성** — 시험용 원시 소켓 헬퍼 `RawPeer("vcan0")`(send/recv). vcan0가 없으면 `GTEST_SKIP()`.

```cpp
TEST(SocketCan, OpenMissingInterfaceFails) { std::string e; EXPECT_EQ(SocketCan::open("nocan9", &e), nullptr);
                                             EXPECT_NE(e.find("nocan9"), std::string::npos); }
TEST(SocketCan, FiltersOnlyFeedbackAndPressure) {
  // peer가 0x2901(확장), 0x401(확장), 0x005(표준), 0x006(표준), 0x2901(표준) 순서로 보냄
  // receive(200ms)를 반복: 받은 것은 정확히 [0x2901 ext, 0x006 std] 두 개
}
TEST(SocketCan, SendIsSeenOnBus) { s->send(*ak45_position_frame(1, 90.0)); // peer가 00000401#000DBBA0 수신
                                   EXPECT_EQ(s->counters().tx_ok, 1u); }
TEST(SocketCan, ReceiveTimesOut) { auto t = steady_clock::now(); EXPECT_FALSE(s->receive(50ms));
                                   EXPECT_LT(steady_clock::now() - t, 200ms); }
```

- [ ] **Step 2: 실패 확인** — Expected: 컴파일 실패.
- [ ] **Step 3: 구현** — CMake에 `socket_can.cpp`, `ament_add_gtest(test_socket_can ...)`.
- [ ] **Step 4: 통과 확인** — `scripts/test.sh --packages-select jax_can` (test 컨테이너에 vcan0 있음) / Expected: 4개 PASS(SKIP 아님).
- [ ] **Step 5: Commit** — `git commit -m "feat(jax_can): poll-based SocketCan with kernel filters and bus error counters"`

---

### Task 5: `can_node` (ROS 연결) + vcan0 통합 시험

**Files:**
- Create: `src/jax_can/src/can_node.cpp`, `src/jax_can/launch/can.launch.py`
- Modify: `src/jax_can/CMakeLists.txt`, `src/jax_can/package.xml`
- Test: `src/jax_can/test/test_can_node_vcan.py`
- Modify: `docs/ARCHITECTURE.md` §5.1 (구현 상태 한 줄)

**Interfaces:**
- Consumes: Task 1 메시지, Task 2–4 클래스
- Produces (ROS, 계획 2–5가 사용):

| 이름 | 형식 | 동작 |
|---|---|---|
| `/can/ak45/command` (sub) | `MotorCommand` | 전체 검사 → 통과한 id 중 `check()==None`인 것만 즉시 송신 + 목표 저장 |
| `/can/servo/command` (sub) | `MotorCommand` | 전체 검사 → armed·비상정지 아니면 즉시 송신(재송신 없음) |
| `/can/command_result` (pub) | `CommandResult` | 명령마다 1개 |
| `/can/ak45/feedback` (pub) | `Ak45Feedback` | `feedback_publish_hz`(50) |
| `/can/pressure_raw` (pub) | `PressureRaw` | 0x006 받을 때마다 |
| `/can/status` (pub) | `diagnostic_msgs/DiagnosticArray` | `status_hz`(2): armed, estop, bus state, 카운터, 모터별 Block |
| `/can/arm` (srv) | `std_srvs/Trigger` | `Ak45Guard::arm()` |
| `/can/estop` (srv) | `std_srvs/Trigger` | `Ak45Guard::estop()` |

파라미터: `can_interface`(string, "can0"), `resend_hz`(10.0), `feedback_timeout_ms`(200), `max_temperature_c`(60), `feedback_publish_hz`(50.0), `status_hz`(2.0). 시작 시 `flock(/tmp/jax_can_<iface>.lock, LOCK_EX|LOCK_NB)` 실패 또는 `SocketCan::open` 실패면 FATAL 로그 후 종료 코드 1. 수신은 별도 `std::thread`(`receive(100ms)` 반복, 종료 플래그 확인). 재송신 타이머: 모든 AK45 id에 `target()`이 있고 `check_hold()==None`이면 송신. 비상정지 중 servo 명령도 거부. QoS: 명령·결과 `reliable, keep_last 10`, 피드백 `SensorDataQoS`.

시험 파일 구조: `conftest` 없이 한 파일. fixture `bus`(python-can `interface="socketcan", channel="vcan0"`), `fake_ak45`(스레드: id 1–4에 50 Hz 피드백, 위치는 id×10°, `stop(id)`로 개별 정지), `node`(subprocess `ros2 run jax_can can_node --ros-args -p can_interface:=vcan0`, 끝에 SIGINT), rclpy 헬퍼(`publish_cmd(topic, ids, degs) -> CommandResult`, `call(srv)`, `frames(id, ext, seconds) -> list[bytes]`).

- [ ] **Step 1: 실패하는 시험 작성** (`test_can_node_vcan.py`, 각 항목이 test 함수 하나)

1. `test_no_motion_before_arm`: ak45 `[1]`, `[10.0]` → result `accepted=True`, `sent_id=[]`, `"NotArmed"` in reason; 0.5 s 동안 0x401 프레임 0개.
2. `test_feedback_published`: `/can/ak45/feedback` 수신, id `[1,2,3,4]`, position `[10,20,30,40]`(±0.05), 모두 `age_s < 0.1`.
3. `test_arm_then_command_and_resend`: `/can/arm` → ak45 `[1]`,`[10.0]` → result `sent_id=[1]`; 다음 1.0 s 동안 0x401 프레임 데이터가 모두 `000186A0`이고 개수 8–13개(즉시 1 + 10 Hz).
4. `test_servo_command`: arm 후 servo `[3]`,`[80.0]` → 버스에 `005#030320` 1개, result `sent_id=[3]`.
5. `test_whole_message_rejected`: arm 후 ak45 `[1,5]`,`[1.0,1.0]` / `[1,1]`,`[1.0,2.0]` / `[1,2]`,`[1.0]` / `[1]`,`[400.0]` / `[1]`,`[nan]` 각각 → `accepted=False`, 0.3 s 동안 id 1 목표 변화 없음(이전 목표 프레임만, 새 값 프레임 0개).
6. `test_estop_holds_last_target`: arm → `[1]`,`[10.0]` → `/can/estop` → `[1]`,`[20.0]` → `sent_id=[]`, `"EStop"` in reason; 1 s 동안 0x401 프레임이 계속 오고 전부 `000186A0`; servo 명령도 `sent_id=[]`.
7. `test_feedback_loss_stops_resend_and_needs_rearm`: arm → `[1]`,`[10.0]` → `fake_ak45.stop(1)` → 0.4 s 뒤부터 0.5 s 동안 0x401 프레임 0개 → `fake_ak45.start(1)` → 0.5 s 동안 0x401 0개(NeedsRearm) → `/can/ak45/feedback`의 id 1 `commandable=False`.
8. `test_pressure_raw`: bus로 `006#010203040506` → `/can/pressure_raw.data == [1,2,3,4,5,6]`.
9. `test_second_instance_exits`: 두 번째 can_node(같은 vcan0)가 5 s 안에 종료 코드 1. 없는 인터페이스(`-p can_interface:=nocan9`)도 종료 코드 1.
10. `test_sigint_exits_when_bus_silent`: fake_ak45 전부 정지 → node에 SIGINT → 2 s 안에 종료, 종료 코드 0.
11. `test_never_sends_brake_or_unknown_ids`: 위 시험들 동안 python-can 리스너가 모은 송신 프레임 전체(모든 시험 공용 `bus` 기록) 중 id가 {0x401–0x404 ext, 0x005 std} 밖인 것 0개. 0x201–0x206(브레이크) 0개.

- [ ] **Step 2: 실패 확인** — CMake에 `ament_add_pytest_test(test_can_node_vcan test/test_can_node_vcan.py TIMEOUT 180)` (package.xml `ament_cmake_pytest` test_depend) / Run: `scripts/test.sh --packages-select jax_interfaces jax_can` / Expected: `can_node` 실행 파일이 없어 FAIL.
- [ ] **Step 3: `can_node.cpp` 구현** — 실행 파일 `can_node`, `install(TARGETS can_node DESTINATION lib/${PROJECT_NAME})`, launch 설치. 의존: `rclcpp`, `jax_interfaces`, `std_srvs`, `diagnostic_msgs`.
- [ ] **Step 4: `launch/can.launch.py`** — 인자 `can_interface`(기본 can0)를 노드 파라미터로 넘김.
- [ ] **Step 5: 통과 확인** — 같은 명령 / Expected: gtest 3개 파일 + pytest 11개 모두 PASS, `colcon test-result` 실패 0.
- [ ] **Step 6: 남은 프로세스 확인** — Run: `docker compose -f docker/compose.yaml run --rm test bash -c "scripts/test.sh --packages-select jax_can >/dev/null; pgrep -c can_node || true"` / Expected: `0`.
- [ ] **Step 7: ARCHITECTURE.md §5.1에 "구현: 계획 1, vcan0 시험 완료(실물 미시험)" 한 줄**
- [ ] **Step 8: Commit** — `git commit -m "feat(jax_can): can_node with arm/estop, hold resend, command results; vcan integration tests"`
