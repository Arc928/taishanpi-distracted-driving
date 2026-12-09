# 分心驾驶检测：当前工作入口

YOLO11n 检测驾驶员用手机，两类固定为 0 `texting`、1 `calling`，训练与推理尺寸 640。
数据为 State Farm（车内侧视）+ 3MDAD（侧面/正面）混合，按司机划分，详细约定与历史见根目录 `AGENTS.md`。

## 当前状态（2026-12-09）

- **本机实测默认方案（场景 C：`phone_v1` + 按需触发 `yolo11n-pose`）**：
  - 手机检测器：`runs/phone_det_v1_20261127_yolo11n/weights/best.pt`（第 74 轮，SHA-256 前缀 `2a5f63b3`，单类 `{0: phone}`），训练集 `data/phone_det_v1_20261127/`（登记 id `phone_det_v1`，`train 11,523 / val 554`）。
  - 姿态与几何规则：`experiments/prototype_scenario_c_20261119/yolo11n-pose.pt`（仅在检出手机帧触发），由 `core/scenario_c.py` 结合驾驶员头部/手腕位置判定 `texting` / `calling`；2026-11-27 方案 A 规则收紧（去头部框虚胖、增加近景大框与正脸中线/眼鼻遮挡否决）将 3MDAD `val` 规则准确率由 `82.1%` 提升至 `95.5%`。
  - 默认阈值 **`0.40`**（严格依据 `phone_det_v1` 554 张 `val` 选定，`score=140`、`3MDAD` 背景误报 `2/99`，见 `experiments/phone_det_v1_20261127/README.md`）。
  - 三基准一次性验收：`external_non_sf` `100/135`（`bg_FP 15/512`，`rule_acc 99.0%`）、`mdad_test` `131/192`（原手机 `150/192`，`bg_FP 3/200`）、`statefarm_eval` `137/188`（`bg_FP 2/264`）。
- **泰山派 RK3566 端侧实机部署（2026-11-29 联调上线，2026-11-30 完成并发与 C 零拷贝加速）**：
  - 工具链位于 `deploy_rknn/`：`phone_v1_rk3566_i8.rknn`（INT8，`4.13 MiB`）+ 按需 `yolo11n_pose_rk3566_hybrid.rknn`（`cv4_head` 混合量化，`4.97 MiB`）+ 时序防抖（`deploy_rknn/temporal.py`）+ 姿态跳帧与位移突变刷新（`--pose-interval 3` / `--pose-refresh-dist 0.75`）；
  - 运行时采用三线程异步流水线（最新帧采集/断流重连 + 预分配预处理 + 按需异步 MJPEG 编码）与 C 零拷贝 DMA 插件（`board/build_rknn_zc.sh` 编译 `librknn_zc.so` 后 `--backend auto` 自动启用）：`val_smoke` 20 张与 `RKNNLite` **20/20** 一致（`max_box_diff=0.0015 px`、`max_kpt_diff=0.00 px`），实测空载 **`21.41 FPS`**（`46.64 ms`）、持机 `pose_interval=3` **`15.09 FPS`**（`66.15 ms`）、进程内存 **`83.7 MiB`**；接入奥比中光 `Astra Pro Plus` `/dev/video0` 网页预览正常工作（详见 `deploy_rknn/README.md` 与根 `AGENTS.md` 第 23、25 节）。
- **保留的双类端到端基线（`e78`）**：
  - 当前训练集：`selftrain_multiview_targeted_round3_20261116/`（train 3854 / val 212，登记 id `train_targeted_round3`）。
  - 网站端到端权重：第 3 轮针对性补充训练第 78 轮（Windows RTX 5080 训练），默认阈值 `0.20`（按 `val` 选定），文件 `runs/multiview_targeted_round3_20261116_yolo11n/weights/best.pt`（SHA-256 前缀 `b9a3dad9`）。
  - 评估留存：3MDAD test `mAP50 0.942 / mAP50-95 0.583`（`@0.20` texting `84/98`、calling `83/94`、bg_FP `6/200`），State Farm `@0.50` `96/96 + 92/92`。
- **`local_demo` 双模式切换**：网页控制面板支持在 **场景 C (`phone_v1`)**（默认）与 **端到端 (`e78`)** 之间实时切换，并在场景 C 下提供“手持校验（防支架）”与“姿态辅助线”开关。
- **Phase 4A 驾驶员人脸疲劳与转头分神监测（2026-12-02 已完成泰山派 RK3566 实体 NPU 联调上线）**：
  - 在场景 C 基础上接入超轻量人脸分支 `models/face/RetinaFace_mobile320.onnx`（SHA-256 `1061ac88…`）+ `models/face/2d106det.onnx`（SHA-256 `f001b856…`），经 `core/face_metrics.py` 与 `deploy_rknn/temporal.py` (`DmsTemporalTracker`) 输出个人 3 秒自适应基线（EAR/MAR/Yaw/Pitch）、闭眼微睡眠 / PERCLOS / 哈欠 / 低头瞌睡 / 转头聊天（`talking_passenger`）与视线偏离（`looking_away`）；
  - 泰山派 RK3566 默认部署 `retinaface_mobile320_rk3566_i8.rknn`（`a5267158…`）+ `landmark_2d106_rk3566_fp16.rknn`（`41b4d364…`），`val_smoke_face` 20 张同框 L2 中位误差 `0.037 px`、EAR/MAR MAE `0.0091`，搭配 `rknn_zc` 整链路巡航 **`14.21 FPS`**（`69.90 ms`）、持机 **`11.11 FPS`**（`89.41 ms`），实况摄像头网页服务（`http://192.168.2.3:8080`）正常运行，全仓 72 项单测通过（详见 `experiments/phase4a_face_dms_20261130/README.md`）。
- **阶段计划与路线图**：详见 `SCENARIO_C_PLAN.md`（Phase 1/2、`local_demo` 双模式与泰山派 RK3566 端侧实机验收均已完成）与 `PHASE4_DMS_PLAN.md`（Phase 4A 已完成泰山派实机部署上线，4B 规划抽烟+喝水 3 类重训）。

## 数据集登记表

`config/datasets.yaml` 登记全部数据集（含 `archive/data/` 下的历史目录）的 id、路径、类型、状态
（active / protected / historical / archived）、上游来源和 manifest 哈希。脚本按 id 定位数据集，
`artifact(目录名)` 也只查登记表，未登记就报错，不再自动回退到归档目录。
- 新建数据集：在登记表加一条（含 parents 和 manifest_sha256），否则 `test_dataset_registry.py` 会失败。
- 移动目录：改对应的 `path:` 一行即可；data.yaml 中的绝对 `path:` 需同步更新。
- manifest 哈希与磁盘不符时单测失败，须先查明数据被谁改动。

## 原始数据位置

`config/sources.yaml` 记录 State Farm、3MDAD 与 COCO 2017 子集原始数据的位置（`root`，可用环境变量 `STATEFARM_ROOT`、`MDAD_ROOT`、`COCO_PHONE_ROOT` 覆盖），
以及清单 `source_image` 列和软链接里写下的原前缀（`recorded`，历史记录，不改）。脚本读取原图时自动把 `recorded` 换算到当前位置。
原始数据换位置后：改 `root` 或设环境变量，然后预览并改写项目内的软链接：

```bash
./.venv/bin/python yolo_phone/relink_sources.py --source mdad          # 预览
./.venv/bin/python yolo_phone/relink_sources.py --source mdad --apply  # 执行，记录写入 archive/relink-*.json
```

新目标有任何一个不存在就整体拒绝。项目内部的链接已于 2026-11-14 全部改为相对链接（`--internal-relative`），项目文件夹整体移动不会失效。
data.yaml 的 `path:` 保持绝对路径（Ultralytics 会把相对路径接到它自己的数据目录下），由单测检查它与所在目录一致。

## 目录

现行数据集都在 `data/` 下（2026-11-14 移入），历史数据在 `archive/data/`；位置以 `config/datasets.yaml` 为准。

| 目录 / 文件 | 用途 |
|---|---|
| `SCENARIO_C_PLAN.md` | 场景 C（单类 `phone` + 姿态规则 + RKNN 部署）实施计划与进度清单 |
| `PHASE4_DMS_PLAN.md` | Phase 4 网约车 DMS 扩展规划（4A 疲劳/转头聊天、4B 抽烟/喝水、4C 看板精调） |
| `data/phone_det_v1_20261127/` | 场景 C Phase 2 当前单类 `phone` 均衡训练集（train 11,523 / val 554） |
| `data/phone_det_v0_20261126/` | 场景 C Phase 1 零人工成本单类 `phone` 基线训练集（历史，已被 `phone_det_v1` 取代） |
| `data/phone_tight_review_20261127/` | 场景 C Phase 2 车内手机紧框审核目录（已审完并导出，历史） |
| `data/selftrain_multiview_targeted_round3_20261116/` | 端到端基线 `e78` 对应的训练集（第 2 轮 + 第 3 轮补充） |
| `data/selftrain_multiview_targeted_round4_20261117/` | 第 4 轮可见正样本回补训练集（train 4323 / val 212，已完成 80 轮训练与留出评估） |
| `data/selftrain_multiview_targeted_round2_20261021/` | 第 2 轮训练集（`targeted_3mdad_round2_20261021/` 审核后导出） |
| `data/selftrain_multiview_gemini_reviewed_20261010/` | 早先混合训练集（含导出确认记录，历史脚本仍引用） |
| `data/gemini38flash_3mdad_v1/` | 3MDAD 审核目录 `review_dataset/`（train/val/test JSON）与训练时快照 |
| `data/multiview_statefarm_3mdad_v1/` | 3MDAD 原始选样、司机划分与审计记录 |
| `data/test_review_3mdad_20261021/` | 测试集审核前基线、`exclusions.csv` 与审核说明 |
| `data/targeted_3mdad_round2_20261021/` | 针对性补充第 2 轮审核目录 |
| `data/targeted_3mdad_round3_20261116/` | 针对性补充第 3 轮审核目录 |
| `data/targeted_3mdad_round4_20261117/` | 针对性补充第 4 轮可见正样本审核目录（已审完并导出） |
| `evals/` | 人工框测试评估 `test_reviewed_eval_*/`、State Farm 评估，以及外部数据推理 `external_checks/`（不参与训练） |
| `runs/` | 各次训练的 best/last、results.csv、args.yaml（中间检查点已清理） |
| `experiments/` | 官方起点各实验与场景 C 原型/训练的计划、日志、验证脚本与说明 |
| `data/dataset_23train_3eval_1of8/` | State Farm 1/8 抽样基础集与 3 司机独立 eval 快照 |
| `deploy_rknn/` | 泰山派 RK3566 端侧 ONNX 导出、RKNN 量化转换脚本与板端运行程序 |
| `models/face/` | Phase 4A 人脸 ONNX/RKNN 模型存放目录（二进制不入库，README 记录 SHA-256） |
| `local_demo/` | 本机摄像头/图片/视频双模式测试网页 |
| `archive/` | 历史数据（含 State Farm 阶段 seed/selftrain/review/remaining/validation）、旧报告与清理记录 |

## 当前配置（唯一来源）

`config/current.yaml` 记录当前端到端基线与场景 C 引擎的训练集、权重及其 SHA-256、默认阈值、imgsz 与 NMS IoU。
网站服务和 `check_validation.py` 的默认值都从这里读取（`train.py` 只认训练计划）。
- 切换网站模型：改 `weights` / `scenario_c` 的 `path` 与 `sha256`；阈值只能按 val 选定后改 `confidence`。改完重启服务并提交 git。
- 哈希不一致时服务拒绝启动；`server.py --weights <路径>` 可临时覆盖，不做哈希比对。
- 类别 id 顺序固定在 `core/labels.py` 的 `NAMES` / `PHONE_NAMES`，不在配置中。
- 各轮专用脚本（`builders/prepare_targeted_round*.py`、`evaluate_reviewed_holdout.py` 等）的默认值是那一轮的历史记录，不跟随当前配置。

## 代码结构

| 位置 | 内容 |
|---|---|
| `train.py` | 按训练计划训练（`experiments/<实验>/plan.yaml`，支持 `behavior` 与 `phone_det` 任务） |
| `evaluate_reviewed_holdout.py` | 人工框评估 3MDAD test/val（mAP 与图像级命中） |
| `check_validation.py` | State Farm 3 位独立司机的图像级评估 |
| `export_targeted_round.py` | 审核完成后把双类补充数据合并进训练集 |
| `relink_sources.py` | 原始数据或项目搬家后改写软链接 |
| `builders/` | 已执行完毕的一次性数据集/审核包构建脚本，保留以说明来源（见 `builders/README.md`） |
| `deploy_rknn/` | 泰山派 RK3566 ONNX 导出、RKNN 转换（含姿态 `cv4_head` 混合量化）与板端运行套件（见 `deploy_rknn/README.md`） |
| `tests/` | 单测：数据安全、配置、登记表、原始数据位置、训练计划、场景 C 几何规则与 RKNN 部署模块 |
| `core/` | 公用逻辑，脚本只从这里导入 |

`core/` 各模块：

| 模块 | 内容 |
|---|---|
| `core/paths.py` | 项目根 `BASE`、`artifact()` 定位活跃或归档数据 |
| `core/io.py` | CSV/JSON 读写、SHA-256 |
| `core/labels.py` | 固定类别 id（`NAMES` / `PHONE_NAMES`）、3MDAD 动作映射、X-AnyLabeling→YOLO 转换与标签校验 |
| `core/splits.py` | 司机划分、选帧、跨划分泄漏检查、State Farm eval 快照 |
| `core/metrics.py` | 人工框评估的 IoU、逐图状态与汇总 |
| `core/config.py` | 读取并校验 `config/current.yaml`（含 `e2e` 与 `scenario_c` 双引擎配置） |
| `core/registry.py` | 按 id 查 `config/datasets.yaml` 中登记的数据集 |
| `core/sources.py` | 读取 `config/sources.yaml`，按本机根目录或环境变量换算原始数据路径 |
| `core/scenario_c.py` | 场景 C 几何判定引擎（`phone` 检测框 + 驾驶员头部/手腕规则与辅助线序列化） |
| `core/face_metrics.py` | 零 PyTorch 人脸疲劳/头姿指标（EAR/MAR/`solvePnP` Yaw-Pitch-Roll 与 3s 基线校准） |

训练统一用 `train.py --plan`：超参只写在计划文件里，结果（`resolved_plan.json` 含 git 提交、`status.json`、`result.json`）
写在计划旁边，最佳轮次按 Ultralytics 实际保存 best.pt 的规则（val mAP50-95 最大）记录。
`experiments/` 里各实验自带的 `run.py`/`train.py` 是历史记录，续训类实验仍需专门脚本。

## 常用命令

已有输出目录一律拒绝覆盖，重跑须换新名称。评估输出建议放在 `yolo_phone/evals/<新目录>`。

```bash
# 人工框评估：test 或 val；--labels-only 只检查标注、不跑模型
./.venv/bin/python yolo_phone/evaluate_reviewed_holdout.py --split test \
  --weights <标签>=<权重.pt> --confirmation '<审核完成说明>' --output yolo_phone/<新目录>

# 在已有训练集上合并一轮审核过的补充数据（第 2 轮起的用法）
./.venv/bin/python yolo_phone/export_targeted_round.py \
  --base yolo_phone/<基础训练集> --targeted yolo_phone/<补充审核目录> \
  --round <轮次标签，如 targeted_round3> --confirmation '<用户原话>' --output yolo_phone/<新训练目录>

# 训练：复制 experiments/plan_template.yaml 到 experiments/<新实验>/plan.yaml，改名称与参数
./.venv/bin/python yolo_phone/train.py --plan yolo_phone/experiments/<新实验>/plan.yaml --dry-run
nohup ./.venv/bin/python -u yolo_phone/train.py --plan yolo_phone/experiments/<新实验>/plan.yaml \
  > yolo_phone/experiments/<新实验>/training.log 2>&1 &

# 数据安全与配置单测（项目根目录运行）
./.venv/bin/python -m unittest discover -s yolo_phone/tests -t yolo_phone

# 本机测试网页
./.venv/bin/python yolo_phone/local_demo/start.py
./.venv/bin/python yolo_phone/local_demo/stop.py
```

网址通常为 http://127.0.0.1:8765，以 `local_demo/runtime.json` 为准。
训练场景为车内摄像头，不代表电脑正面摄像头的准确率。
