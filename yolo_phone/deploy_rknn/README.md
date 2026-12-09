# 场景 C 泰山派 RK3566 部署工具链 (`deploy_rknn`)

本目录把场景 C（`phone_v1` 单类手机检测 + 按需 `yolo11n-pose` 姿态判定 + [core/scenario_c.py](../core/scenario_c.py) 几何规则 + 时序防抖状态机）拆成三段式流水线：

1. **本机 Mac（ONNX 导出 + 数值对齐 + 打包）**
   - [export_rknn_onnx.py](export_rknn_onnx.py)：冻结 Conv+BN 并拆出 3 尺度检测/姿态分支头，导出静态 `640×640` 单文件 ONNX（`opset=12`），并用 `onnxruntime` 核对与原 PyTorch `.pt` 逐框/逐关键点一致。
   - [prepare_convert_bundle.py](prepare_convert_bundle.py)：生成自包含的 `transfer/rknn_convert_bundle.zip`（含防泄漏校验过的 640×640 预 letterbox 校准图、20 张 `val_smoke` 基准图及 FP32 参考结果）。
   - [prepare_pose_hybrid_bundle.py](prepare_pose_hybrid_bundle.py)：从 `rknn_convert_bundle` 提取姿态模型与校准/基准数据，生成轻量的 `transfer/rknn_pose_hybrid_bundle.zip` 用于姿态混合量化。
   - [prepare_face_convert_bundle.py](prepare_face_convert_bundle.py) & [face_postprocess.py](face_postprocess.py)：Phase 4A 人脸模型（`RetinaFace_mobile320.onnx` + 静态化 `2d106det_static.onnx`）打包与预处理/解码，生成 `transfer/rknn_face_convert_bundle.zip`（含 100 张 3MDAD 前向校准图/裁剪与 20 张 `val_smoke_face` 参考）。
2. **Grok Bot 云电脑（Linux x86_64 转 `.rknn` + PC 模拟器校验）**
   - [setup_grok_env.sh](setup_grok_env.sh) 与 [convert_rknn.py](convert_rknn.py)：安装 `rknn-toolkit2==2.3.2`，编译 `phone_v1_rk3566_i8.rknn` 与 `yolo11n_pose_rk3566_{i8,fp16}.rknn`，并与 Mac FP32 参考结果对比掉点。
   - [convert_pose_hybrid.py](convert_pose_hybrid.py)：对 `yolo11n-pose` 执行混合量化（主干与特征融合保持 INT8、关键点 `cv4` 分支保留 FP16），自动在 PC 模拟器对比 `kpt_out` / `cv4_head` / `auto_plus_kpt` 并产出推荐模型 `yolo11n_pose_rk3566_hybrid.rknn`（实测 `cv4_head` 最优）。
   - [convert_face_rknn.py](convert_face_rknn.py)：编译 Phase 4A `retinaface_mobile320_rk3566_i8.rknn`（`quant_img_RGB2BGR=True` + `mean=[104,117,123]`）与 `landmark_2d106_rk3566_fp16.rknn`（推荐 FP16，同时生成 INT8 对照）并在模拟器对照 `val_smoke_face_ref.json`。
3. **泰山派 RK3566 Armbian / Debian（板端 NPU 运行时）**
   - [prepare_board_bundle.py](prepare_board_bundle.py)：打包自包含的 `transfer/taishanpi_board_app.zip`（含板端一键启停脚本 [board/board_service.sh](board/board_service.sh)）。
   - [board_ctl.sh](board_ctl.sh)：本机 Mac 通过 SSH 一键启停板端服务（自动同步 `board_service.sh`、启动后等待 `/health` 就绪、支持 `start` / `stop` / `restart` / `status` / `logs -f` / `--open` / `npu`）。
   - [board/check_board.sh](board/check_board.sh) 与 [board/setup_debian13.sh](board/setup_debian13.sh)：核对 BSP `/dev/rknpu*` 或 6.1 内核 DRM 节点 `/dev/dri/renderD128`（`DRIVER=RKNPU`）与 `librknnrt.so`（`v2.3.2`），并用 `uv` 创建 Python 3.12 独立环境绕开系统默认 Python 3.13/3.14 与 `rknn-toolkit-lite2` 不兼容问题。
   - [board/engine.py](board/engine.py) 与 [board/run_board.py](board/run_board.py)：默认加载 `phone_v1_rk3566_i8.rknn` + `yolo11n_pose_rk3566_hybrid.rknn`，采用**三线程异步流水线（最新帧采集 + 断线重连 / NPU 推理 / 按需异步 MJPEG 编码）**、**预分配零分配 letterbox 预处理**与 **手机位移突变刷新姿态缓存（`--pose-refresh-dist 0.75`）**；支持 `rknn_zc`（C `librknnrt` 零拷贝 DMA + INT8/FP16 原地阈值解码，板端运行 [board/build_rknn_zc.sh](board/build_rknn_zc.sh) 编译 [board/csrc/rknn_zc.c](board/csrc/rknn_zc.c) 生成 `librknn_zc.so` 后 `--backend auto` 自动启用，实测空载 `21.41 FPS`、持机 `pose_interval=3` `15.09 FPS`）、`rknn`（`RKNNLite` 回退）与 `onnx`（CPU 冒烟）后端，附带 [board/tune_npu.sh](board/tune_npu.sh) 与 [board/benchmark_board.py](board/benchmark_board.py)。

## 常用命令

```bash
# 0. 本机 Mac 一键启停泰山派板端服务（默认 192.168.2.3）
./yolo_phone/deploy_rknn/board_ctl.sh            # 一键启动（自动同步脚本并等 /health 就绪）
./yolo_phone/deploy_rknn/board_ctl.sh --open     # 启动并自动打开监控网页
./yolo_phone/deploy_rknn/board_ctl.sh status     # 查看状态与温度/NPU 频率
./yolo_phone/deploy_rknn/board_ctl.sh logs -f    # 实时查看板端日志
./yolo_phone/deploy_rknn/board_ctl.sh stop       # 停止服务

# 1. 生成 Grok Bot 转换包（以及姿态混合量化补充包、Phase 4A 人脸转换包）
./.venv/bin/python yolo_phone/deploy_rknn/prepare_convert_bundle.py
./.venv/bin/python yolo_phone/deploy_rknn/prepare_pose_hybrid_bundle.py
./.venv/bin/python yolo_phone/deploy_rknn/prepare_face_convert_bundle.py

# 2. 生成泰山派板端运行包
./.venv/bin/python yolo_phone/deploy_rknn/prepare_board_bundle.py

# 3. 本机用 ONNX 后端直接冒烟验证板端应用
./.venv/bin/python transfer/taishanpi_board_app/run_board.py \
  --phone-model transfer/rknn_convert_bundle/models/phone_v1_rknn.onnx \
  --pose-model transfer/rknn_convert_bundle/models/yolo11n_pose_rknn.onnx \
  --backend onnx --source transfer/rknn_convert_bundle/val_smoke --web-port 0
```
