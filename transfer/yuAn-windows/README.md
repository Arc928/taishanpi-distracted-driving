# 驭安 · 第 3 轮训练包（Windows + RTX 5080）

这个包是自包含的，不需要在这台 Mac 上跑任何东西。整个 `yuAn-windows/` 目录拷到 Windows 就能用。

## 里面有什么

```
yuAn-windows/
├── dataset/            第 3 轮训练集，4066 张真实图片（不是软链接）+ 标签 + manifest
│   ├── images/train    3854 张
│   ├── images/val      212 张（与第 2 轮 val 完全相同，所以结果可直接对比）
│   ├── labels/         4066 个 YOLO 标签（其中 2025 个是空文件 = 背景图）
│   ├── data.yaml
│   └── manifest.csv / summary.json / human_review_receipt.json
├── weights/
│   ├── yolo11n_official.pt   官方起点 sha256 0ebbc80d…
│   └── e52_best.pt           当前网站权重 sha256 eb63ae94…（只做对照，起点不用它）
├── plan_round3.yaml    训练计划，超参与第 2 轮逐项一致，只有 device 改成 0
├── setup_env.bat       Windows 一键配置脚本（调用 setup_env.ps1，免去改执行策略）
├── setup_env.ps1       创建 .venv、先装 cu128 PyTorch、再装 ultralytics 并自动校验
├── verify_env.bat      仅重跑环境与数据校验的快捷入口（调用 verify_windows.py）
├── verify_windows.py   检查 Python/CUDA/sm_120 算子、权重哈希、4066 组数据哈希与 YOLO 冒烟
├── train_windows.py    训练入口（校验哈希、拒绝覆盖、写 result.json）
└── README.md           本文件
```

**为什么图片要复制而不是拷链接**：项目里 `images/` 下 4066 个条目全是绝对路径软链接，指向
`/Users/arc928/Downloads/…`。这些路径在 Windows 上不存在，Ultralytics 会报 0 张图。所以已经按
manifest 逐张复制真实文件，并用 manifest 里的 `image_sha256` 校验过——4066 张全部一致。

## 一、装环境与校验（Windows，一次性）

RTX 5080 是 Blackwell 架构（sm_120），**老版本 PyTorch 不支持**，必须装 CUDA 12.8 及以上版本轮子。

### 方式 A：一键脚本（推荐）

先装好 Python 3.12（3.10/3.11 也行，别用 3.13，安装时勾选 `Add python.exe to PATH`），然后在本目录直接运行：

```bat
setup_env.bat
```

或者在 PowerShell 中：

```powershell
powershell -ExecutionPolicy Bypass -File .\setup_env.ps1
```

脚本会自动查找 Python 3.10–3.12、创建 `.venv`、先安装 CUDA 版 `torch`/`torchvision`（`cu128`）、再安装 `ultralytics==8.4.172`，最后自动运行 `verify_windows.py`（检查 RTX 5080 Conv2d/NMS 核函数、权重与全部 8132 个数据文件哈希）和 `train_windows.py --dry-run`。

常用可选参数：
- 重建损坏的虚拟环境：`.\setup_env.bat -Recreate`
- PyPI 下载慢时指定镜像：`.\setup_env.bat -PyPIIndexUrl https://pypi.tuna.tsinghua.edu.cn/simple`
- 单独重跑校验：`.\verify_env.bat`（跳过逐图哈希用 `.\verify_env.bat --quick`）

### 方式 B：手动配置（备用）

```powershell
# 1. 装 Python 3.12（3.10/3.11 也行，别用 3.13）
#    https://www.python.org/downloads/release/python-3129/
#    安装时勾选 "Add python.exe to PATH"

# 2. 建虚拟环境
cd C:\path\to\yuAn-windows
python -m venv .venv
.venv\Scripts\Activate.ps1
# PowerShell 若报"禁止运行脚本"：Set-ExecutionPolicy -Scope Process RemoteSigned

# 3. 先单独装 CUDA 版 PyTorch —— 顺序很重要，先装 torch 再装 ultralytics，
#    否则 pip 可能给你装成 CPU 版
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128

# 4. 验证 CUDA 能用（必须看到 True 和 5080）
python -c "import torch;print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"

# 5. 装其余依赖
pip install ultralytics==8.4.172
```

第 4 步必须打印 `True NVIDIA GeForce RTX 5080`。如果打印 `False`，就是 torch 装成了 CPU 版，
卸掉重装：`pip uninstall torch torchvision -y` 再回到第 3 步。

> 如果 cu128 装不上，看 [PyTorch 官网](https://pytorch.org/get-started/locally/) 选对应的 nightly 或更高
> CUDA 版本。5080 需要 torch ≥ 2.7。

## 二、先试跑（30 秒，确认没配错）

```powershell
python train_windows.py --plan plan_round3.yaml --dry-run
```

正常会先打印 CUDA 报告，再打印解析出的参数。要检查的是：
- `CUDA 可用：NVIDIA GeForce RTX 5080`
- `dataset_manifest_sha256` 是 `fd01bbb6ef395fd881c0bf2262049e9456c5fb611373dad9b1c89a9bd85ad633`

两个都对就可以真跑了。

## 三、正式训练

```powershell
python train_windows.py --plan plan_round3.yaml
```

- 输出在 `runs/multiview_targeted_round3_20261116_yolo11n/`
- 进度看 `runs/…/results.csv`，或 `runs/…/` 下的曲线图
- 跑完自动写 `result.json`（含 best 轮次和 best.pt 的 SHA-256）

**预计耗时**：第 2 轮在 Mac 的 MPS 上 80 轮花了 205 分钟。5080 单卡 fp32 大约快 8–15 倍，
估计 **15–25 分钟**。如果超过 1 小时还没结束，多半是跑到 CPU 上了，Ctrl+C 停下检查第 4 步。

## 四、跑完把结果拿回来

把这两个文件拷回 Mac，其他不用带：

```
runs/multiview_targeted_round3_20261116_yolo11n/weights/best.pt
runs/multiview_targeted_round3_20261116_yolo11n/results.csv
```

放到 `yolo_phone/runs/multiview_targeted_round3_20261116_yolo11n/` 下（目录要新建）。
回来后我会跑阈值选择和 test 回归，确认没退化再决定要不要换网站模型。

## 几条规矩（和项目里一致，别绕）

1. **选模只看 val，test 只在最后看一次。** 阈值也只能依 val 定。
2. **起点是官方 `yolo11n.pt`，不是 `e52_best.pt`。** 用 e52 当起点会变成"继续训练"，
   增益里就混进了多训的轮数，和第 2 轮没法比。e52 放着是给你做对照的。
3. **`train:` 块里不要写 `data` / `project` / `name` / `imgsz` / `model` / `resume`**，
   脚本会直接报错拒绝。这些由计划顶层字段和脚本决定。
4. **一个计划只跑一次。** 运行目录已存在会被拒绝，要重跑就改 `name`。

## 想调参怎么办

超参想改就改 `plan_round3.yaml` 的 `train:` 块，但**改了就不是和第 2 轮的可控对照了**，
要单独记一次实验。常见几个：

| 目的 | 怎么改 | 注意 |
|---|---|---|
| 更快 | `batch: 64` + `lr0: 0.00667` | 学习率要按 batch 线性缩放，否则不收敛 |
| 省显存 | `batch: 8`，`lr0` 保持 | 5080 有 16G，3854 张 640 图 batch 16 绰绰有余 |
| DataLoader 卡住 | `workers: 0` | Windows 用 spawn 起进程，个别环境会死锁 |
| 想训久一点 | `epochs: 120` | 但就失去和第 2 轮的对照意义了 |

5080 显存 16G，这套数据 `batch` 开到 64 都没问题，但**这一轮建议别动**——
先把"只加数据"这一个变量测出来。

## 有问题看这里

| 症状 | 原因 |
|---|---|
| `CUDA 可用: False` | torch 装成 CPU 版，重装 cu128 轮子 |
| `Dataset not found` 或 `0 images` | 没在 `yuAn-windows/` 目录下跑，`data.yaml` 里的 `path: .` 是相对路径 |
| `起点权重哈希与计划不符` | 权重文件拷坏了，重新拷 `weights/yolo11n_official.pt` |
| PowerShell 禁止运行脚本 | `Set-ExecutionPolicy -Scope Process RemoteSigned` |
| 训练卡在 "Scanning" 很久 | 正常，首次会建标签缓存，4000 张约 10 秒 |
| `DataLoader worker exited unexpectedly` | `workers` 改 0 |
