# Phase 4 DMS 扩展规划：疲劳驾驶 + 转头聊天 + 抽烟喝水

> **核心思路**：延续场景 C 的“感知与决策解耦 + 轻常驻与重按需”架构——主干单次检测多类实体（`phone` / `cigarette` / `drink`），常驻超轻量人脸分支（`RetinaFace_mobile320` + `2d106det`）实时输出眼/嘴/头部姿态指标，原有 `yolo11n-pose` 仅在检出手持物体时按需触发，最终由统一时间戳状态机仲裁全部驾驶行为。

---

## 1. 整体架构与 RK3566 NPU 算力预算

```text
摄像头帧 (640×480)
 ├── [常驻·每帧]     模型A: 物体主检测 (YOLO11n INT8, 640×640, ~46 ms)
 │                    ├── Phase 4A: 继续沿用 {0: phone} (phone_v1_rk3566_i8.rknn)
 │                    └── Phase 4B: 升级为 3 类 {0: phone, 1: cigarette, 2: drink}
 │
 ├── [常驻·每1~2帧]  模型B: 人脸分支 (RetinaFace_mobile320 INT8 + 2d106det FP16)
 │                    ├── 闭眼 EAR / PERCLOS + 打哈欠 MAR  ──▶ 疲劳驾驶
 │                    └── solvePnP (Yaw / Pitch) + 嘴部活动 ──▶ 转头聊天 / 视线偏离 / 低头瞌睡
 │
 └── [按需·仅检出物体时] 模型C: yolo11n-pose (已有 hybrid.rknn, ~58 ms, interval=3)
                      └── 手腕与躯干关联 ──▶ 区分 texting/calling、过滤支架手机与杯架水瓶
                                              ↓
                             统一多事件时间状态机 (DmsTemporalTracker, 按秒计时 + 优先级仲裁)
```

| 阶段 | 模型 | 单次 NPU 耗时 | 调度策略 | 均摊耗时 |
|---|---|---|---|---|
| 物体主检测 | `phone_v1` / `cabin_obj` (YOLO11n INT8) | ~`46 ms`（实测） | 每帧 | `46.0 ms` |
| 人脸定位 | `RetinaFace_mobile320` INT8 | `11.6 ms` NPU（含前后处理 `~16.2 ms`，实测） | 每 2 帧 / 丢失重检 | `8.1 ms` |
| 人脸关键点 | `2d106det` (192×192 FP16) | `10.4 ms` NPU（含裁剪+PnP `~14.2 ms`，实测） | 每帧（用上帧关键点框跟踪） | `14.2 ms` |
| 骨架姿态 | `yolo11n-pose` Hybrid（已有） | ~`58 ms`（实测） | **仅检出物体时按 `interval=3`** | 空载 `0 ms` / 持物 `19.0 ms` |

- **实测端侧帧率（2026-12-02 泰山派 RK3566 实体 NPU）**：默认 `rf_i8 + lmk_fp16` 巡航监控（手机 + 疲劳 + 转头，`face_interval=2`）**`14.21 FPS`**（`69.90 ms`）；持机触发姿态（`pose_interval=3`）**`11.11 FPS`**（`89.41 ms`）；实况摄像头网页服务内存约 **`125–128 MiB`**（备选全 INT8 巡航可达 `15.32 FPS`，全 FP16 巡航 `13.10 FPS`）。
- **视角前提**：疲劳驾驶（眼/嘴）与转头聊天（Yaw/Pitch）基于前向/仪表台视角（与 Astra Pro Plus 实测机位及 3MDAD `RGB2` 一致）；纯侧视 State Farm 仅用于物体检测评估，不用于人脸疲劳与转头评估。

---

## 2. 分阶段实施路线

### Phase 4A：疲劳驾驶 + 转头与乘客聊天（当前阶段）
1. **模型选型与实证核验**：
   - 选用 Rockchip 官方 Zoo 兼容的 `RetinaFace_mobile320.onnx` + InsightFace 106 点人脸对齐模型 `2d106det.onnx`；
   - 先用实图核验通道顺序、均值方差、106 点拓扑索引与 `solvePnP` 符号约定，再编入纯 NumPy/OpenCV 逻辑。
2. **零 PyTorch 核心算法与多事件时间状态机**：
   - `core/face_metrics.py`：EAR（含大偏航角透视保护 `max(left, right)`）、MAR、`solvePnP` 头姿（Yaw/Pitch/Roll）与个人 3 秒中位基线校准器 `DriverBaselineCalibrator`；
   - `deploy_rknn/face_postprocess.py`：`RetinaFace` 4200 prior 解码、`2d106det` 192×192 仿射裁剪与逆映射；
   - `deploy_rknn/temporal.py`：保留原有 `TemporalAlertTracker` 不变，新增 `DmsTemporalTracker`（按真实时间戳秒数计时：闭眼微睡眠 `≥1.5s`、30s 滑窗 `PERCLOS ≥28%`、持续哈欠 `≥1.2s` 与 60s 计数、未看手机低头 `≥2.0s`、转头 `≥2.5s` 过滤看后视镜并结合嘴部活动区分 `talking_passenger` / `looking_away`、优先级仲裁）。
3. **端到端接入与 RKNN 转换包**：
   - `local_demo/`：支持开启/关闭“疲劳与转头监测”、实时 HUD 读数、眼嘴轮廓叠加与“重新校准基线”；
   - `deploy_rknn/board/`：保持 `phone + pose` C 零拷贝 `librknn_zc.so` 不变，扩展 `ScenarioCBoardEngine` 与 `run_board.py` 支持可选人脸模型（`onnx` / `rknn`）；
   - `deploy_rknn/prepare_face_convert_bundle.py` & `convert_face_rknn.py`：产出 Linux `x86_64` Grok Bot 转换包 `transfer/rknn_face_convert_bundle.zip`（含防泄漏核验的 `3MDAD train` 校准集与 `val` 基准参考）。
4. **离线验证与单测门禁**：
   - 在 `3MDAD val front`（及可选外部去重子集）做离线评估，严禁读取 `3MDAD test`（440）与 `State Farm eval`（452）；
   - 全仓单测保持 100% 通过。

### Phase 4B：抽烟 + 喝水（3 类 `cabin_obj` 主检测）
1. **数据集构建与登记**：
   - `core/labels.py` 与 `train.py` 新增 `task: cabin_obj`（`{0: phone, 1: cigarette, 2: drink}`），保留原有 `behavior` 与 `phone_det` 双轨不动；
   - 复用本机 `coco2017_phone_subset` 中的 `bottle`/`cup` 标注转 `2: drink`；将 State Farm `c6` 与 3MDAD 喝水帧从背景清洗并补紧框；补充传统香烟与电子烟实拍样本（按人划分，覆盖手持/近嘴及困难负样本）。
2. **RTX 5080 训练与不退化门禁**：
   - 从官方 `yolo11n.pt` 训练 80 轮，先在原有三基准（外部 647 / 3MDAD 440 / State Farm 452）确认 `phone` 召回与误报不退化，再依据 `val` 定各类独立置信度阈值。
3. **板端 C 零拷贝扩展与规则耦合**：
   - 扩展 `deploy_rknn/board/csrc/rknn_zc.h` / `rknn_zc.c` 与 `rknn_postprocess.py` 支持多类解码与按类 NMS；
   - 在 `core/scenario_c.py` 接入 `smoking` / `drinking` 几何关联规则（过滤杯架水瓶与车内杂物）。

### Phase 4C：统一看板与精调收尾
- 升级网页多维告警状态灯、EAR/MAR/Yaw 实时趋势与违规事件抓拍存证；
- 视 4A/4B 实机盲点，按需评估戴眼镜眼部裁剪二分类小模型或下脸部 ROI 香烟补检。

---

## 3. 工程红线（全程严格遵守）

1. **双轨不退化**：保留现有 `{0: texting, 1: calling}` (`e78`)、`{0: phone}` (`phone_v1`)、`TemporalAlertTracker` 及 `ScenarioCBoardEngine` 仅手机模式的向后兼容。
2. **严格防泄漏门禁**：`3MDAD test`（440 张）、`State Farm eval`（452 张）、外部 `647` 张基准绝不用于训练、INT8 校准或阈值调参；所有转换包与训练集生成前执行 SHA-256 碰撞检查。
3. **板端零 PyTorch 依赖**：`core/face_metrics.py`、`deploy_rknn/face_postprocess.py`、`deploy_rknn/temporal.py` 与 `deploy_rknn/board/` 只能依赖标准库、`numpy`、`cv2`（及可选 `onnxruntime`/`rknnlite`）。
4. **单测门禁**：每次修改后 `yolo_phone/tests/` 全部单测须 100% 通过。

---

## 4. Phase 4A 进度清单（Checklist，2026-12-02 已完成泰山派 RK3566 实体 NPU 联调上线）

- [x] 下载 `RetinaFace_mobile320.onnx`（SHA-256 `1061ac88…`）与 `2d106det.onnx`（SHA-256 `f001b856…`）并完成实图通道（`BGR - [104,117,123]` vs 内置 `Sub 127.5 / Mul 0.0078125` RGB）/106 点拓扑索引/`solvePnP` 符号核验
- [x] 实现零 PyTorch `deploy_rknn/face_postprocess.py` 与 `core/face_metrics.py`
- [x] 升级 `deploy_rknn/temporal.py`（新增 `DmsTemporalTracker` 多事件时间状态机）
- [x] 更新 `config/current.yaml` 与 `core/config.py`（可选 `face_dms` 配置与 SHA-256 校验）
- [x] 扩展 `deploy_rknn/board/engine.py`、`run_board.py`、`board_service.sh` 与 `prepare_board_bundle.py`
- [x] 扩展 `local_demo/server.py` 与 `local_demo/index.html` 支持疲劳与转头实时监测
- [x] 构建 Grok Bot 转换包脚本 `prepare_face_convert_bundle.py` 与 `convert_face_rknn.py`（产出 `transfer/rknn_face_convert_bundle.zip`，0 防泄漏碰撞，静态 `2d106det_static.onnx` 等价误差 `0.00e+00`）
- [x] 完成 `3MDAD val front` 离线评估（`102/110` 检出、`pose_ok 99.02%`、Mac CPU `6.09 + 3.30 ms`）、`72` 项单测及 `run_board` / `local_demo` 冒烟验证
- [x] 完成 RK3566 `.rknn` 转换、实体 NPU 精度/帧率验收与泰山派 `/dev/video0` 实机联调上线：默认 `retinaface_mobile320_rk3566_i8.rknn`（`a5267158…`）+ `landmark_2d106_rk3566_fp16.rknn`（`41b4d364…`）在 `val_smoke_face` 20 张上同框 L2 中位误差 `0.037 px`、EAR/MAR MAE `0.0091`，搭配 `rknn_zc` 整链路巡航 **`14.21 FPS`**（`69.90 ms`）、持机 **`11.11 FPS`**（`89.41 ms`），实况摄像头网页服务（`http://192.168.2.3:8080`）正常运行（详见 `experiments/phase4a_face_dms_20261130/README.md`）

> **下一步（Phase 4B）**：按实机联调体感微调阈值/告警文案，随后推进 3 类 `cabin_obj`（`phone` / `cigarette` / `drink`）数据构建与训练。
