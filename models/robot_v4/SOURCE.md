# 출처

- 받은 파일: `JAXV4_Assembly_description.zip` (사용자, 2026-11-29), sha256 `5eac8a70e7d8d0fa238675574084decb1e4266f440f488da0e1cbfce8ec219f9`
- Fusion URDF/XACRO Exporter v3.1.1이 내보냄. 파일은 수정하지 않았다.

| 파일 | 용도 |
|---|---|
| `urdf/JAXV4_Assembly.urdf` | 원본 URDF 전체. 이 레포는 **목과 머리만** 쓴다: `Neck_base_1_1`, `Neck_base_2_1`, `NECK`, `Head_1`과 그 고정 관절 4개 (`src/jax_description/scripts/gen_head_xacro.py`가 빌드 때 꺼냄) |
| `meshes/JAXV4_Assembly/` | 위 네 링크의 시각(.dae)·충돌(.stl) 메시만. 팔·손 메시는 가져오지 않았다 |

## 팔을 쓰지 않는 이유

팔·손은 계속 `models/robot_v3`다. 정책·조회표·`joints.yaml`이 v3로 만들어졌고, v4 팔은 그것과 다르다(영 자세에서 비교, 2026-11-29):

- `shoulder_roll_to_shoulder_yaw`(AK45_2) 회전축이 **반대**이고 한계가 [−50, 0]°다(v3 과제용 URDF는 [0, 50]°). v3 원본 URDF_1109와 같은 부호다.
- AK45 네 관절의 위치는 같다(0.00 mm). 그 아래는 다르다: 손목 0.2–1.2 mm, 손가락·RotationBody **4.7–5.6 mm**.
- 링크 좌표축도 다르다(회전 관절이 모두 +Z축을 쓰도록 다시 내보냄).

## 카메라 자리

URDF에 카메라 링크는 없다. `Head_1` 메시의 눈 슬롯이 D415 케이스 모양으로 파여 있어 거기서 자세를 구했다(ARCHITECTURE §5.3).
