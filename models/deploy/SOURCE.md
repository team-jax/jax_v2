# 출처

- 레포: https://github.com/team-jax/JaxIsaacLab, 경로 `artifacts/deploy_2026-11-05/`
- 커밋: `f0a0e7e30f1781472005dea6abe67dd9bb180ece` (2026-11-18, `models/robot_v3`와 같은 커밋)
- 가져온 날: 2026-11-26

| 파일 | 원본 | 처리 |
|---|---|---|
| `grasp_lift_25550.onnx`, `grasp_lift_25550_meta.json` | 같은 이름 | 그대로 복사. 정책: 관측 45 → 행동 11, 60 Hz (모델 README 8절) |
| `handover_state_25550_example.json` | 같은 이름 | 그대로 복사(시험용 기준값) |
| `raise_grid_v65_{basec,m3c,p3c}.npz` | `.pt` | `scripts/convert_deploy_tables.py`로 변환. 키 `ts`(6) `gx`(13) `gy`(31) `dq`(6×13×31×8, rad), float32 |
| `pregrasp_grid_v65_{basec,m3c,p3c}.npz` | `.pt` | 같음 |
| `hand_theta_v65.npz` | `.pt` | 키 `gx` `gy` `theta_deg`(13×31) |
| `reach_mask_v65.npz` | `.pt` | 키 `gx` `gy` `valid`(13×31, bool). 원본의 문자열 `note`: "v65 reach map (turned approach) minus (-14,-12) (reach-in push 13.6 mm) and the isolated (-14,+12)" |

변환은 torch가 필요해서 런타임 이미지 밖 임시 컨테이너에서 한 번만 했다(`pip install torch` CPU판). 값은 바꾸지 않았다(텐서를 `numpy()`로 그대로 저장).
