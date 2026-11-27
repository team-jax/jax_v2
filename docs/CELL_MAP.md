# 큐브 칸별 파지 성공 지도 (2026-11-27)

도구:
- `scripts/cell_map.py`: 체인 + MuJoCo 직접 실행, ROS 없음.
- `scripts/cell_map_ros.py`: 같은 칸을 ROS 스택으로 실시간 확인.

자세한 결과는 `_coord/cellmap/ANALYSIS.md`에 있다. 지도, CSV, 그림도 같은 폴더에 있다.

## 쓰는 법 (test 컨테이너)

```
JAX_BUILD_VOLUME=jax_build_robust docker compose -f docker/compose.yaml run --rm -e ROS_DOMAIN_ID=89 \
  -v <out>:/out test python3 scripts/cell_map.py map --out /out --sensing ideal live --trials 2
... python3 scripts/cell_map.py report --out /out          # cellmap.png, cells.csv, REPORT.md
... python3 scripts/cell_map.py trace --out /out --x -0.415 --y 0.17 --yaw 15 --render
... bash -c "source /build/install/setup.bash && python3 scripts/cell_map_ros.py --out /out --cell=-0.415,0.17,15 --trials 3"
```

- 칸 = `/sim/reset random_cube`가 고르는 reach 칸 164개. 큐브는 칸 중심에 놓는다.
- `live` 모드는 실제 스택을 흉내 낸다.
  - robot_service의 실측 틱 간격(늦은 틱, 몰린 틱)
  - 100 ms 압력 프레임
  - 30 Hz 큐브
- `--ak45-slew on`(기본)은 sim_node의 AK45 에뮬레이터처럼 AK45 관절을 1 rad/s 이하로 따라가게 한다.
- `--patch`는 **실험용**이다. 스크립트 프로세스 안에서만 체인 상수를 바꾸고 src는 그대로 둔다.

## 알아둘 점

- **`test_chain_mujoco`처럼 목표각을 바로 넣으면 결과가 낙관적이다.**
  - 그 방식의 지도는 99.3 %다.
  - 실제 AK45(그리고 sim_node)는 1 rad/s 속도 제한으로 따라간다. 그 제한과 실측 타이밍을 넣으면 97.1 %다.
  - ROS 명령 기록을 MuJoCo에 재생해 보면 속도 제한이 있어야만 ROS 결과가 재현된다.
  - 앞으로의 스윕과 결정 검증에는 속도 제한을 넣는다.
- **약한 칸의 원인: 스크립트 밀기(README 7.3, 30스텝 = 0.5 s)가 가장자리·구석 칸에서 1.1–1.84 rad/s를 요구한다.**
  - 기준 칸은 0.64 rad/s다.
  - 1 rad/s 제한에 걸린 관절만 늦어져 손 경로가 휘고, 손가락이 큐브를 2–3 cm 밀고 돌린다.
  - 그 뒤 정책이 모서리를 집어 큐브를 떨어뜨린다("no lift", "cube lost during the return").
- 적용(2026-11-27 사용자 결정, ARCHITECTURE §5.5):
  - `PUSH_MOVE` 30 → 60(1.0 s)
    - 전체 지도 98.3 % (짝비교 p = 0.01)
    - ROS 약한 칸 4/4 (기존 1/9)
  - 손가락-큐브 접촉 condim 4, torsion 0.005 m
    - 고무 큐브와 12 mm 패드의 접촉면을 반영한다.
    - 지도 전체 효과는 미미하다(97.6 vs 97.1 %). 둘을 함께 쓰면 98.6 %다.
  - `test_chain_mujoco`에 AK45 1 rad/s 추종과 라이브 약한 칸 시험을 넣었다.
- 이제 `cell_map.py`의 기본값이 새 체인(60스텝)과 새 접촉이다. 예전 동작은 `--patch PUSH_MOVE=30 --contact a_mu2.0_c3`로 본다.
