# 출처

- 레포: https://github.com/team-jax/JaxIsaacLab
- 경로: `artifacts/deploy_2026-11-05/robot_v3/`
- 커밋: `f0a0e7e30f1781472005dea6abe67dd9bb180ece` (2026-11-18)
- 가져온 날: 2026-11-26. 파일은 수정하지 않았다(`diff -r` 동일).

| 파일 | 용도 |
|---|---|
| `urdf/JAXV3_Assembly.urdf` | **이 레포가 쓰는 URDF.** 모델(grasp_lift_25550)·조회표·경로를 만든 과제용 URDF_1109. 관절 부호가 모델 README 규약(문서 규약)과 같다. 메시 경로는 상대 경로(`../meshes/...`) |
| `urdf/JAXV3_Assembly_1109_original.urdf` | 원본 URDF_1109(참고용). `shoulder_roll_to_shoulder_yaw`(Isaac 1)의 부호가 과제용과 반대. 메시 경로가 `package://JAXV3_Assembly_description/...`이고 일부 충돌 메시(`*_1_collision.stl` 등)가 이 폴더에 없어 그대로는 열리지 않는다 |
| `meshes/JAXV3_Assembly/` | 시각 메시(.dae, 1108 파일)와 충돌 메시(.stl, `*_fromV2_collision.stl`) |

과제용과 원본의 차이는 모델 README 5.1절과 과제용 URDF 머리 주석에 있다.
