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

## 4. 启动实时检测

### 摄像头 + 局域网网页预览（推荐，默认 `--pose-interval 3` 姿态跳帧缓存）
```bash
.venv_board/bin/python run_board.py --source /dev/video0 --width 640 --height 480 --fps 30 --web-port 8080 --show-pose
```
然后在同局域网电脑浏览器打开 `http://<泰山派IP>:8080` 即可看实时画面、手机/姿态叠加框、告警状态以及调整阈值、防支架开关与姿态缓存间隔（`1/3/5` 帧）。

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
