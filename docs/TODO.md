# TODO — 정해지지 않은 것

> 2026-11-26 작성, 2026-11-28 갱신. 결정된 것은 [`ARCHITECTURE.md`](ARCHITECTURE.md) §9에 있다.
> 항목이 정해지면 여기서 지우고 ARCHITECTURE.md에 반영한다. 번호는 코드·문서가 가리키므로 다시 매기지 않는다(옮긴 번호는 맨 아래).
> 정해지기 전까지 구현은 "임시 처리" 열대로 한다. 실물에서 정하는 순서와 방법은 [`HANDOFF.md`](HANDOFF.md) §5(로드맵 A).

| # | 항목 | 왜 필요한가 | 누가 / 언제 | 임시 처리 |
|---|---|---|---|---|
| 1 | **압력 센서 ↔ 패드 배선 순서, 송신 주기** | 형식은 펌웨어로 확정(2026-11-27, ARCHITECTURE §9 #10): team-jax/CAN_STM `feature/fsr-pressure-sensors`(54bacfd) `Fsr_Send` = 표준 0x006, 6바이트, 100 ms, byte k = 센서 k+1의 12비트 ADC ≫ 4, 분압 3V─FSR─핀─10 kΩ─GND. `jax_common.pressure`가 이 공식으로 해석한다. 남은 것: 센서 1–6이 어느 손가락 어느 마디인지(모델 순서 README 6.1 = 손가락 1·2·엄지 첫 마디, 그다음 끝 마디), 주기(모델은 60 Hz, 펌웨어 10 Hz → `FSR_PERIOD_MS` 20 이하 권장), 브랜치를 보드에 올리기 | 사용자 / 펌웨어 담당, 실물 첫 시험(HANDOFF A6) | finger_node 파라미터 `pressure_order`(기본 순서 그대로)로 배선 순서를 넣는다. 패드 k를 눌러 `/can/pressure_raw`에서 오른 바이트 j → `pressure_order[k] = j` |
| 2 | **압력 ADC → 힘(N) 보정표** | 닫기 힘 제어(7.5)와 완료 판정(7.8)은 N 값을 쓴다. 쥠 판정 문턱 0.3 N | 실물 시험(추를 올려 측정, HANDOFF A6) | 데이터시트 곡선(모델 README 6.3)의 역함수(`jax_common.pressure.adc10_to_force_n`) |
| 3 | **RealSense D455 실물 장착 위치**(최종: 머리) | 큐브 위치(관측 28–36), 조회표 입력 (dx, dy), 큐브 각도 | 사용자(머리 URDF·장착 위치), 보정은 #4 | 카메라는 D455(ARCHITECTURE §9 #8). 모델 기본값 = **머리 URDF 전까지의 임시 자리**: `camera_mount:=custom`, base_link 안 xyz (0.005, −0.1059648, 1.343737), rpy (0, 65°, −90°) = 홀더 기하로 피치 65° + 회전축 0.16 m 올림, reach 164칸 전부 보임(`scripts/camera_coverage.py`). **이 자리는 실물에 없다**: 실물 첫 시험은 실제로 단 자리에 맞춰 인자를 준다(실물 홀더면 `camera_mount:=holder camera_pitch_deg:=<잰 각>`, 45°에서 107칸, 65°에서 137칸). **지금 런치는 카메라 xacro 인자를 넘기지 않는다**(`description.launch.py`) → 기본값이 아니면 먼저 고침(HANDOFF A8). 머리 URDF가 생기면 `camera_parent`·`camera_xyz`·`camera_rpy`를 머리 장착값으로 바꾸고 `camera_coverage.py one --mount custom …`로 다시 확인(HANDOFF C3). 머리가 관절로 움직이면 vision_node가 영상 stamp 시점의 TF를 읽어야 하고(지금은 최신 TF, HANDOFF B4), 시뮬레이터·coverage 도구는 움직이는 부모를 아직 거부한다. IMU로 피치·롤 잡기는 사용자가 보류(2026-11-27, HANDOFF C1) |
| 4 | **카메라 외부 보정** (카메라 → 로봇 위치·회전) | 설치 각도 1° 오차 → 50 cm 거리에서 약 9 mm. 학습 범위는 ±5 mm, 각도 ±3° | 3번이 정해진 뒤. 손 마커 보정은 사용자가 보류(HANDOFF C2) | 보정 도구 없음. 실물 첫 시험은 줄자로 잰 큐브 자리 5곳과 `/vision/cube`를 비교해 확인만 한다(HANDOFF A8, 합격 ≤ 5 mm / 3°) |
| 5 | **어깨 피치축 → 책상 윗면 실측 높이 d** | 조회표 섞기 e = 0.4725 − d, 관측 30번 dz = 0.415 − d (모델 README 7.1) | 실물 설치 때(HANDOFF A5) | 파라미터로 두지 않음(2026-11-26 결정). 계산은 사양값 0.4725 m. init이 카메라로 재서 ±1 cm 밖이면 거부(`table_d_m`). 카메라가 붙기 전에는 `skip_table_check: true` + 줄자 |
| 6 | **모터별 회전 방향 실물 확인** | v1 값(전부 +1)은 `verified: false`. 모델 README 5.1은 원본 URDF_1109 대비 Isaac 1(어깨 롤)만 부호가 반대라고 적고 있어, v1의 +1과 맞는지 확인해야 한다 | 실물 첫 시험(HANDOFF A3) | v1 값. 관절마다 2°를 보내 실물과 RViz 모델이 같은 쪽으로 도는지 본다 |
| 7 | **서보 영점(`zero_deg`)과 쓸 수 있는 범위** | v1 `calibration.json`은 전부 90°다. v1 STATUS의 사용자 영점표는 다르다(손가락 둘째 마디 0°, W_PITCH 90°, W_X·W_YAW 미측정, F_ROT 미정). **RotationBody(서보 6)**: 모델은 들어올리기 동안 0° → −170°로 돌리므로 v1 90°로는 범위 밖이다. 실물 서보가 170°를 도는지, 부호는 어느 쪽인지 확인해야 한다. **손가락 둘째 마디**: 영점 90°면 관절 90–120°는 서보 180° 초과라 못 쓴다(모델은 0–60°만 씀) | 실물 측정(HANDOFF A4) | v1 값(90°). 단 RotationBody는 `zero_deg = 175`, sign +1(0° ↔ 175°, −170° ↔ 5°). 손가락 둘째 마디 관절 한계 0–90° |
| 8 | **관절↔모터 축 실물 확인** | v1 표 그대로 쓰기로 했지만 실물로 확인한 적은 없다. 특히 서보 9번(W_PITCH)이 아래팔을 비트는지(Isaac 4) 손목을 굽히는지(Isaac 5), Isaac 2가 AK45인지 (모델 README 13.16) | 실물 첫 시험(HANDOFF A3) | v1 표 |
| 10 | **서보 시작 자세** | 서보는 현재 위치를 몰라 첫 명령에 한 번에 점프한다 | 실물 첫 `/init`(HANDOFF A2) | init_service가 늘어뜨린 자세(로봇 0°)로 보낸다(구현됨). 사람이 보는 상태에서 init |
| 11 | **손가락 패드 마찰** | 모델은 손가락–큐브 마찰 2.0으로 학습했다. PLA끼리(0.3–0.5)면 큐브가 빠진다(모델 README 13.8) | 하드웨어, 실물 측정(HANDOFF A6) | 실물 큐브는 고무로 감쌌다(사용자). 시뮬은 μ 2.0 + 손가락–큐브 condim 4, torsion 0.005 m(고무 큐브와 12 mm 패드의 면 접촉, ARCHITECTURE §9 #14). μ만 2.5로 올려도 나아지지 않았다. 실물 μ는 아직 안 잼: 경사면 시험 μ = tan θ(학습값 2.0 ↔ θ ≈ 63°), 잰 값으로 `cell_map.py` 지도를 다시 돌린다 |
| 12 | **큐브 ArUco 마커 사양과 큐브·책상 겉모습** | 큐브 윗면에 ArUco 마커가 있다(사용자, 2026-11-26). 사전·ID·크기에 따라 vision_node 검출 설정과 시뮬 텍스처가 정해진다. 큐브 몸체 색·재질(고무 포함, #11)과 책상 색(어두운 계열)도 시뮬 렌더링에 쓴다 | 사용자 | `DICT_4X4_50`, ID 0, 40 mm. 큐브 중간 회색, 책상 짙은 회색(모두 파라미터: vision_node `marker_dictionary`, `marker_id`, `marker_size_m`) |
| 13 | **`manual` 큐브 출처의 가정** | 카메라 없이 잡을 때 큐브 위치를 모른다. 정책은 60 Hz 큐브 위치를 받아야 한다 | 실물 첫 시험(HANDOFF A9) | 기준 (−0.285, 0.26) + (dx, dy), z 0.760에 놓였다고 보고, 엄지 + 손가락 1·2 중 하나가 0.3 N 이상(README 7.8 쥠)인 첫 스텝부터 손끝 중점(보낸 목표 순운동학) + 그때의 오프셋으로 움직인다고 가정. 시뮬 기준 위치에서 5/5 `done`. 실물에서는 큐브가 미끄러져도 추정은 모른다(체인은 복귀 뒤 완료 판정에서 `failed`). manual 모드는 유지(사용자) |
| 14 | **실물 RealSense 드라이버 설정** | 실물 `/vision/cube`가 나오려면 드라이버가 `/camera/camera/...` 토픽으로 정렬 뎁스를 내야 한다. 지금 이미지에 `ros-jazzy-realsense2-camera`가 없고, `robot.launch.py`에 드라이버가 없고, compose dev가 USB를 넘기지 않는다 | 실물 첫 시험 전(HANDOFF A7) | 없음(실물에서는 `vision`을 못 씀, `manual`만). 제안: `align_depth.enable: true`, SHM 프로필(vision_node처럼), 드라이버 TF 끔(URDF가 냄), 컬러 1280×720(848×480에서 마커 24–30 px) + 뎁스 848×480(Min-Z 약 35 cm) |
| 15 | **can0 어댑터와 설정** | can_node는 can0가 1 Mbps로 올라와 있어야 시작한다. bus-off 자동 복구 여부에 따라 버스 에러 뒤 동작이 달라진다 | 실물 첫 시험(HANDOFF A1) | 비트레이트 1 Mbps(ARCHITECTURE §2·§7)만 정해짐. 어댑터 종류·드라이버, `restart-ms`, `txqueuelen`, 재부팅 뒤 유지 방법은 TBD(SETUP §11). bus-off면 `/can/status` ERROR → 잡기 중단 |

## ARCHITECTURE §9로 옮긴 것

| # | 항목 | 옮긴 날 | 어디 |
|---|---|---|---|
| 9 | 큐브가 손에 가려질 때 위치 처리 | 2026-11-28 (결정 2026-11-27) | ARCHITECTURE §9 #11, §5.5 "큐브 출처". 쥔 동안 손끝 중점 + 오프셋, 쥐기 직전에 가려지면 쥠이 생기는 스텝에 1.5 s 이내 마지막 프레임으로 오프셋. 쥐지 않았으면 마지막 유효값 유지(속도 0) + `missing_steps`, raise·settle·push에서 120스텝(2 s) 넘게 못 보면 중단, grasp·return은 체인 시한(10 s / 5 s). 시뮬 카메라 잡기 4/4. 실물 시험 후 다시 본다 |
