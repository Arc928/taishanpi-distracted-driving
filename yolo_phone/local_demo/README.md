# 本机实时测试网页（`local_demo`）

模型路径、SHA-256 校验与默认阈值统一读取 [config/current.yaml](../config/current.yaml)。当前支持双引擎实时切换：

- **场景 C · `phone_v1`（默认，`default_engine: scenario_c`）**：
  - 单类手机检测器 `runs/phone_det_v1_20261127_yolo11n/weights/best.pt`（第 74 轮，SHA-256 前缀 `2a5f63b3`，默认阈值 `0.40`），仅在检出手机帧按需触发 `yolo11n-pose.pt` 并由 `core/scenario_c.py` 判定 `texting` / `calling`。
  - 支持在页面开启/关闭 **手持校验（防支架）**、**姿态辅助线** 与 **疲劳与转头监测（Phase 4A）**。
  - 启用 `config/current.yaml` 的 `face_dms` 段后，自动校验并加载 `models/face/RetinaFace_mobile320.onnx` + `2d106det.onnx`（ONNX Runtime），页面实时展示 EAR / MAR / Yaw / Pitch 读数、3 秒自适应基线状态与眼嘴轮廓，提供 **重新校准基线**（`/api/dms/recalibrate`）与重置（`/api/dms/reset`）接口。
- **端到端 · `e78`（保留基线，`e2e`）**：
  - 双类行为模型 `runs/multiview_targeted_round3_20261116_yolo11n/weights/best.pt`（第 78 轮，SHA-256 前缀 `b9a3dad9`，默认阈值 `0.20`）。

服务仅监听 `127.0.0.1`，图片和视频不保存到训练集；推理尺寸固定 `640`，启动前强制核对权重 SHA-256（命令行 `--weights <路径>` 可临时覆盖）。

启动与停止（在项目根目录）：

```bash
./.venv/bin/python yolo_phone/local_demo/start.py
./.venv/bin/python yolo_phone/local_demo/stop.py
```

打开命令输出的本机网址（通常为 http://127.0.0.1:8765）。
支持开启摄像头、选择或拖入图片/视频、切换检测引擎、调整置信度阈值与保存当前检测结果图。
首次开启摄像头时由用户在浏览器中允许权限（仅申请视频，不申请麦克风）；视频建议使用 H.264 MP4。
预览按摄像头/视频的原始帧独立刷新，实时推理上传最长边 640，页面分别显示画面帧率、检测帧率、端到端延迟与推理耗时。

`runtime.json` 保存实际端口、活跃引擎与服务 PID；`server.log` 保存启动和错误日志（均已 gitignore）。
无需新增 Python Web 框架依赖，使用现有环境与标准库运行。

说明：端到端 `e78` 训练于固定车内视角，在电脑前置摄像头等跨场景下泛化较弱；场景 C `phone_v1 + pose` 兼顾外部跨场景与车内检测，连续流模式（`stream=1`）下已接入 `DmsTemporalTracker` 按秒计时判断疲劳与转头状态，板端实机部署见 [deploy_rknn/README.md](../deploy_rknn/README.md)。
