# 泰山派 RK3566 (Armbian / Debian) 板端部署说明

本目录可独立拷贝到泰山派（`aarch64` Armbian / Debian）上运行**场景 C（`phone_v1` INT8 + 按需触发 `yolo11n-pose` 混合量化 + 几何规则 + 时序防抖 + 姿态跳帧缓存）**，内置局域网 MJPEG 实时预览页面。

## 1. 先检查板子 NPU 驱动与运行时

在泰山派终端执行：

```bash
chmod +x check_board.sh setup_debian13.sh
./check_board.sh
```

确认以下两项均显示 `[OK]`：
1. NPU 设备节点存在：支持传统 `/dev/rknpu*` 或 Linux 6.1 BSP DRM 节点 `/dev/dri/renderD128`（`DRIVER=RKNPU`，主线内核无此驱动）；当前用户需在 `render` / `video` 组。
2. `/usr/lib/librknnrt.so`（或 `/usr/lib/aarch64-linux-gnu/librknnrt.so`）存在，且版本与转换 `.rknn` 时使用的 `rknn-toolkit2` 一致（推荐 `2.3.2`）。

> 若 `librknnrt.so` 版本过低，请从 `airockchip/rknn-toolkit2` 下载对应版本的 `rknpu2/runtime/Linux/librknn_api/aarch64/librknnrt.so` 覆盖 `/usr/lib/librknnrt.so`。

## 2. 配置 Python 3.12 运行环境（避开系统默认 Python > 3.12）

Debian 13（Python 3.13）及 Armbian 社区版（Python 3.14）默认 Python 高于 3.12，而瑞芯微官方 `rknn-toolkit-lite2` `.whl` 最高仅支持到 Python 3.12。`setup_debian13.sh` 会自动用 `uv` 建一个独立的 Python 3.12 虚拟环境 `.venv_board`，不动系统 Python；若板端走 USB 共享网络拉取 PyPI 较慢，可传入本地预下载的 `.whl` 离线安装：

```bash
./setup_debian13.sh
# 使用本地离线 wheel 文件：
# ./setup_debian13.sh /path/to/rknn_toolkit_lite2-2.3.2-cp312-cp312-manylinux_2_17_aarch64.whl
```

## 3. 放入 `.rknn` 模型文件

把 Grok Bot 在 `rknn_output/` / `rknn_hybrid_output/` 里转换好的模型拷到本目录的 `models/` 下：

- `models/phone_v1_rk3566_i8.rknn`（常驻主模型，INT8）
- `models/yolo11n_pose_rk3566_hybrid.rknn`（默认推荐按需姿态模型，`cv4_head` 混合量化；备选全 FP16 `yolo11n_pose_rk3566_fp16.rknn` 或全 INT8 `yolo11n_pose_rk3566_i8.rknn`）
- `models/retinaface_mobile320_rk3566_i8.rknn` + `models/landmark_2d106_rk3566_fp16.rknn`（可选 Phase 4A 人脸疲劳与转头监测默认推荐组合；备选 `retinaface_mobile320_rk3566_fp16.rknn` / `landmark_2d106_rk3566_i8.rknn`，放进 `models/` 后 `run_board.py` 自动启用，可用 `--no-face-dms` 关闭）

## 4. 启动实时检测

### 一键后台启停（推荐，免终端阻塞）
```bash
./board_service.sh            # 后台启动（默认 /dev/video0、640x480@30、8080 端口、--show-pose）并等待 /health 就绪
./board_service.sh status     # 查看 PID、推理后端、FPS 与温度/NPU 频率
./board_service.sh logs -f    # 实时查看日志（logs -n 50 看最近 50 行）
./board_service.sh restart    # 重启服务
./board_service.sh stop       # 优雅停止服务并清理 PID 文件
```
如需透传额外参数给 `run_board.py`，可使用 `./board_service.sh start -- --conf 0.35`，或覆盖环境变量如 `BOARD_PORT=8081 ./board_service.sh`。

### 摄像头 + 局域网网页预览（手动前台运行，三线程异步流水线 + 按需编码）
```bash
.venv_board/bin/python run_board.py \
  --source /dev/video0 --width 640 --height 480 --fps 30 \
  --web-port 8080 --web-fps 15 --cv-threads 2 --show-pose
```
然后在同局域网电脑浏览器打开 `http://<泰山派IP>:8080` 即可看实时画面、手机/姿态叠加框、告警状态、阶段耗时与板载温度/NPU 频率。无人打开 `/stream.mjpg` 时自动跳过 `draw_overlay` 与 JPEG 编码，仅保留推理与告警状态更新。

主要运行时调优参数：
- `--pose-interval 3`（默认）：连续持机时每 3 帧触发 1 次姿态推理，中间复用缓存；
- `--pose-refresh-dist 0.75`（默认）：手机中心位移超过 `0.75 * head_scale` 时立即提前刷新姿态缓存，消除举机瞬间延迟；
- `--backend auto`（默认）：检测到同目录存在 `librknn_zc.so` 时自动选用 `rknn_zc`（C 零拷贝），否则回退 `rknn`（`RKNNLite`）；也可显式传 `--backend rknn` / `rknn_zc` 做 A/B 对比；
- `--web-fps 15` / `--jpeg-quality 80`：限制网页 MJPEG 编码帧率，避免抢占 NPU 推理线程 CPU；
- `--cv-threads 2`：控制 OpenCV 线程数；`--fourcc MJPG` 可切换摄像头像素格式；
- `--no-async`：关闭采集/编码异步线程，退回单线程同步模式，用于 A/B 帧率对比。

### 编译启用 C 零拷贝后端（推荐，`librknn_zc.so`）
板端若已安装 `gcc`，执行一条命令即可编译 C 零拷贝 DMA 插件 `librknn_zc.so`；编译后 `--backend auto` 会自动优先启用 `rknn_zc`（未编译时自动回退到 `RKNNLite` `rknn`）：

```bash
./build_rknn_zc.sh
```

在泰山派 RK3566 实体 NPU 上实测（`phone_v1_rk3566_i8` + `yolo11n_pose_rk3566_hybrid`，`val_smoke` 20 张与 `RKNNLite` 逐框/逐关键点 **20/20 一致**，`max_box_diff=0.0015 px`、`max_kpt_diff=0.00 px`）：
- **空载 IDLE**：`58.63 ms (17.00 FPS)` → **`46.64 ms (21.41 FPS)`**（+25.9%）
- **持机每帧姿态 (`--pose-interval 1`)**：`134.31 ms (7.42 FPS)` → **`104.43 ms (9.56 FPS)`**（+28.8%）
- **持机跳帧缓存 (`--pose-interval 3`)**：`84.08 ms (11.86 FPS)` → **`66.15 ms (15.09 FPS)`**（+27.2%）
- **进程内存 (`VmRSS`)**：`103.5 MiB` → **`83.7 MiB`**（节省约 `19.8 MiB`）

### NPU 调频与板端基准压测
```bash
./tune_npu.sh status       # 查看 NPU 当前频率/调频器与 SoC 温度
./tune_npu.sh performance  # 锁定 NPU 最高主频（压测推荐）
./tune_npu.sh ondemand     # 恢复 rknpu_ondemand 动态调频

# 预处理 & 模型逐阶段耗时基准（可用 --backend rknn / rknn_zc 做 A/B 对比）
.venv_board/bin/python benchmark_board.py --backend auto --iters 60 --output-json bench.json
```

### 指定模型文件（例如 Pose 切换全 FP16 备份）
```bash
.venv_board/bin/python run_board.py \
  --phone-model models/phone_v1_rk3566_i8.rknn \
  --pose-model models/yolo11n_pose_rk3566_fp16.rknn \
  --source /dev/video0 --web-port 8080 --show-pose
```

### 离线图片 / 视频冒烟测试（不开启网页，图片目录模式自动关闭姿态缓存）
```bash
.venv_board/bin/python run_board.py --source test_images/ --web-port 0 --save-dir ./out
```

## 5. 常见问题排查

- **`Invalid RKNN model version` / `Driver version mismatch`**：`librknnrt.so`、`rknn-toolkit-lite2`、`rknn-toolkit2` 三者版本不一致；统一到 `2.3.2`。
- **无法打开 `/dev/video0`**：检查 `ls -l /dev/video*` 和 `v4l2-ctl --list-devices`，把当前用户加入 `video` 组（`sudo usermod -aG video $USER` 后重新登录）。
- **无图形桌面报错**：默认无 `--display` 不会弹窗，仅跑终端日志 + HTTP 网页预览；接 HDMI 屏幕才需要加 `--display`。
