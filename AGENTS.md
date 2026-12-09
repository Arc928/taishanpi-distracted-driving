# 项目说明（AGENTS.md）

本文件记录“分心驾驶检测”项目的当前约定。当前入口见 `yolo_phone/README.md`，
历史过程位于 `yolo_phone/archive/docs/`（State Farm 阶段记录 `SPLIT23_ROUND2.md` 也在此）。
2026-11-02 起部分目录已移动，第 3–12 节中的旧路径按第 16 节映射查找。

## 1. 目标与标注

使用 State Farm Distracted Driver 数据训练 YOLO11n，后续部署方向为瑞芯微 RKNN（资料在 `work/`）。
原数据只有整图分类，没有检测框；必须区分分类标签、人工框和模型伪标签。

| 原始类别 | 行为 | 固定目标 id |
|---|---|---|
| c1 / c3 | 左右手玩手机 | 0 `texting` |
| c2 / c4 | 左右手打电话 | 1 `calling` |
| c0 / c5-c9 | 其他行为 | 背景，空标签 |

人工确认的实际行为可以纠正弱整图类别，但不得改变目标 id 顺序。
`p014_c2_img_86001` 已由用户纠正为 texting，当前训练标签为 0，并保留源 c2 记录。

标注范围：texting 框持机手和手机，不含扶方向盘的手；calling 框持机手、手机及附近脸部，
不框整个人。只识别驾驶员，乘客拿手机不属于任务。

## 2. 环境与固定数据源

直接使用现有 `./.venv/bin/python`，无需重建环境。
Python 3.12.14、PyTorch 2.14.1（MPS 可用，Apple M1 Pro）、Ultralytics 8.4.172。
版本锁定在 `yolo_phone/requirements-lock.txt`。
X-AnyLabeling 4.1.0 位于 `/Applications/X-AnyLabeling.app`。

固定源目录（不要移动或删除）：

```text
/Users/arc928/Downloads/state-farm-distracted-driver-detection
  driver_imgs_list.csv
  imgs/train/c0..c9/     # 22424 张、26 位司机
  imgs/test/            # 无标签，本项目不用
```

## 3. 当前目录（2026-11-14 数据集移入 data/ 后）

```text
yolo_phone/
  config/                         # current.yaml 当前配置；datasets.yaml 数据集登记表
  core/                           # 公用逻辑包；顶层 *.py 为命令行入口
  data/
    selftrain_multiview_targeted_round2_20261021/ # 最新训练集 train 3449 / val 212
    selftrain_multiview_gemini_reviewed_20261010/ # 上一版混合训练集，现行脚本仍引用
    targeted_3mdad_round2_20261021/ # 针对性补充的审核目录
    gemini38flash_3mdad_v1/         # 3MDAD 审核目录 review_dataset/（train/val/test）
    multiview_statefarm_3mdad_v1/   # 3MDAD 选样、司机划分与审计
    test_review_3mdad_20261021/     # 测试集审核前基线与 exclusions.csv
    dataset_23train_3eval_1of8/     # State Farm 基础抽样集与 3 司机独立 eval
  evals/                          # 人工框测试评估 test_reviewed_eval_*、external_checks
  experiments/                    # 各训练实验的计划、日志、val 对照与阈值选择；plan_template.yaml
  runs/                           # 各次训练的 best/last、results.csv、args.yaml
  local_demo/                     # 本机摄像头、图片、视频测试网页
  archive/                        # 历史数据、阶段文档、旧报告及清理记录
```

本文其他各节提到的数据集目录名都不变，现位于 `data/` 下；记录中的旧绝对路径按 `archive/cleanup-2026-11-14-move.json` 映射。

下文第 3–12 节的权重路径与指标为当时记录；最新权重见第 15 节。
State Farm 阶段的 seed/selftrain/review/remaining/validation 目录已在 `archive/data/`。
还保留新种子与第一轮的权重。更早旧五司机方案的模型权重已删除。
第三轮全量方案（12251 张）及其脚本已停止、删除；不再使用该方案。

2026-10-09 用户确认整理：18 个历史数据目录移至 `archive/data/`，10 个旧脚本移至
`archive/scripts/`，7 份过程记录移至 `archive/docs/`，旧杂项日志在 `archive/scratch/`。
自动预览图和停用的 YOLO-World/CLIP 权重移入废纸篓，项目内减少约 602 MiB；尚未清空废纸篓。
路径映射、废纸篓位置与核验结果见 `archive/cleanup-2026-10-09.json`。
旧 seed 的真实图片仍在 `archive/data/seed/images/train/`，依赖它的软链接已修复。
人工 JSON、标签、预测 JSON、统计和保留模型均按哈希核验为未改变。
历史配置中的路径已适配归档位置，原配置及两份当前 manifest 原版在 `archive/config-originals/`。

当前脚本（2026-11-14 整理后，见第 17 节）：
- 顶层：`train.py`、`evaluate_reviewed_holdout.py`、`check_validation.py`、`prepare_targeted_round.py`、
  `export_targeted_round.py`、`relink_sources.py`。
- `builders/`：已执行完毕的一次性构建脚本 `prepare_dataset.py`、`prepare_multiview.py`、`export_multiview.py`、
  `prepare_test_review.py`。
- `tests/`：全部单测，在项目根运行 `./.venv/bin/python -m unittest discover -s yolo_phone/tests -t yolo_phone`。
- 公用逻辑在 `core/`：`paths`、`io`、`labels`、`splits`、`metrics`、`config`、`registry`、`sources`。
- `continue_split.py`、`annotation_io.py`、`train_seed.py` 已删除，可从 git 历史找回。
归档旧脚本已于 2026-11-02 删除（移入废纸篓，见第 16 节）。

## 4. 数据与验证约定

**独立 eval 司机固定为 p016、p021、p026，其余 23 位为 train。**
用户已确认该划分，保持 1/8 抽样、seed=42、每位司机每个原始类别取 `ceil(数量/8)`。
train 2474 张（源 texting 507 / calling 512 / 背景 1455），eval 452 张（96 / 92 / 264）。
基础集正样本缺少检测框，不能直接拿其 `data.yaml` 训练；训练使用派生的已标注数据集。

**eval 司机任何图片都不能进入训练，一张都不行，包括背景。**
只从 `dataset_23train_3eval_1of8/manifest.csv` 的 `split == 'train'` 选样本，必须按司机划分。
新 eval 快照：`dataset_23train_3eval_1of8/eval_files_sha256.json`（716 个现有文件）。
旧五司机数据已移至 `archive/data/dataset/`，其图像和标签保持内容不变；
快照为 `archive/data/seed/val_snapshot.json` 和
`archive/data/validation_check/val_files_sha256.json`（1021 个文件）。
修改验证文件前先核对哈希。
旧划分的 p039、p081 已获准在新划分进入训练，旧五司机汇总不再是新模型的独立评估。

**漏检正样本不能当背景。** 源 c1-c4 无框且未确认有效检测标注的图片必须排除。
**伪标签门槛**：唯一正确类框、置信度 >=0.8（严格场景 0.85），无 >=0.5 的错类竞争框。
当前筛选对 >=0.5 的同类多框也排除。低置信和漏检送人工，不降低门槛刷数量。
**训练与推理尺寸固定 640。**

## 5. 当前训练与结果

原 150 张人工种子及第二轮补标已复用为 250 张种子，训练 30 轮。
第一轮新划分自训练集 1422 张，训练 20 轮。
用户随后明确回复“修完了”，最近 140 张复核中采用 127 张：
27 张修改正样本、46 张接受预填、54 张背景；13 张仍无框的源正样本排除。
15 张旧伪标签被人工结果覆盖，新增 112 张，当前训练集 1534 张：
实际标签 texting 507 / calling 499 / 背景 528，23 位 train 司机均覆盖。
用户原始 JSON 保持原样；导出快照和确认记录在当前集 `reviewed_json/` 与 `human_review_receipt.json`。

第二轮配置最多 20 轮、batch 16、MPS；patience=10 在第 11 轮触发提前停止。
旧种子拟合指标最佳为第 1 轮，依既有规则使用其 best.pt，未根据独立 eval 挑模型。
训练配置里的 val 是 250 张种子，与 train 重叠，mAP 仅表示拟合保持。

同三位独立司机、阈值 0.5 的图像级结果：

| 指标 | 新划分第一轮 | 人工补标后第二轮 |
|---|---:|---:|
| texting 命中 | 96/96 | 93/96 |
| calling 命中 | 87/92 | 92/92 |
| 背景误报 | 2/264 | 2/264 |

texting 新增漏检均为 p016 c3；1 张 p026 calling 图同时出现 texting 错类框。
calling 全数命中不等于每个框都正确。真实检测 mAP 需要独立 eval 的人工检测框。
训练司机诊断：p039 calling 6/17→13/17、p081 calling 17/22→21/22；
p081 背景误报 1/62→4/62。它们与训练重叠，不能作为独立泛化结论。

历史结论仍有效：
- 旧 p081 全程未参与训练，其问题是未见司机的姿态/外观组合，绿色手机不是主因。
  当时训练池已有 48 张绿色手机样本，其中 47 张进入训练。
- 分辨率对照 calling 命中 640/960/1280 为 108/100/42，增大分辨率没有帮助。
- 高置信伪标签自训练有天花板，补独立司机与困难姿态比堆同司机容易样本更重要。
- 旧五司机 @0.5 第一轮/第二轮：texting 130/136→132/136、calling 108/131→106/131、
  背景误报 11/377→7/377；这些是历史图像级统计。

## 6. 常用命令

已有目录拒绝覆盖，重新运行须指定新名称；直接使用当前环境。

```bash
# 当前划分的抽样方式；现有目录已存在，重跑须换输出名
./.venv/bin/python yolo_phone/builders/prepare_dataset.py --sample-every 8 --seed 42 \
  --val-subjects p016 p021 p026 --output yolo_phone/dataset_23train_3eval_1of8

# 训练（2026-11-14 起）：超参只写在 experiments/<实验>/plan.yaml，模板 experiments/plan_template.yaml
./.venv/bin/python yolo_phone/train.py --plan yolo_phone/experiments/<实验>/plan.yaml --dry-run

# 当前三司机独立评估；脚本默认就是新划分
./.venv/bin/python yolo_phone/check_validation.py \
  --weights <权重.pt> --output yolo_phone/validation_<新名字>

# 本机测试启动 / 停止
./.venv/bin/python yolo_phone/local_demo/start.py
./.venv/bin/python yolo_phone/local_demo/stop.py
```

本机网址通常为 http://127.0.0.1:8765，实际运行状态见 `local_demo/runtime.json`。
预览与推理独立刷新，实时上传最长边 640、模型尺寸 640，默认阈值 0.5。
30 FPS 测试视频实测预览 30、检测约 29.5 FPS，非真实摄像头准确率验证。
用户实际使用电脑前置/USB 摄像头正面拍摄；这与车内侧视训练场景不同，当前模型泛化差。
改善该场景需要新增实际场景的人工标注训练与独立评估数据，方案尚未授权构建。

## 7. 后续事项

2026-10-10 已按用户请求测试外部 `Multi-Class Driver Behavior Image Dataset/texting_phone/` 的全部 1561 张。
输出为 `yolo_phone/external_checks/multiclass_texting_20261010/`，脚本 `test_external_texting.py`，
使用最新 best.pt、640、阈值 0.5；只做推理，源文件未改，未加入训练。
1505 张与原 State Farm 文件 SHA-256 一致，其中 178 张与实际训练图重合。
另外 56 张经全部 22424 个原始文件的大小及哈希核验，无精确重复。
@0.5：总体 texting 命中 1460/1561，State Farm 部分 1458/1505，其他场景仅 2/56；
@0.25 其他场景也仅 3/56，说明跨场景表现很弱。总体分数不能当独立泛化成绩。
助手查看两张其他场景命中，其中一张框含扶方向盘的手；有框不代表定位正确。
这些仍是整图类别诊断，不是检测 mAP，且只测 texting，不能据此估计背景误报率。

当前清理已完成，测试服务保持运行。下一轮训练方案尚未指定。
可从现有 train 优先补与 texting 漏检、背景混淆相似的困难姿态；eval 不能进入训练。
若改为针对正面摄像头采集新数据，先明确用户授权与新数据的训练/评估划分。

## 8. 2026-10-10 多视角数据重建（最新）

用户已授权下载 3MDAD 并按项目重建，明确选择“混合 State Farm＋3MDAD”。
原始新数据固定在 `/Users/arc928/Downloads/3MDAD/`：白天侧面/正面 RGB 各 111017 张，
共 50 位参与者，800 个头手 .mat 标注；CRC 全量通过，逐文件 SHA-256 在原始目录。
头手框不等于本项目行为检测框，不能直接改成 texting/calling 标签。

新目录 `yolo_phone/multiview_statefarm_3mdad_v1/` 已完成：
- 原有效 State Farm 1534 张保留，实际标签 507 texting / 499 calling / 528 背景；
  标签副本哈希、来源及 p014 人工纠正均保留，不把旧伪标签升级为人工真值。
- 3MDAD 按 seed=42 固定 35 train / 5 val / 10 test，具体名单见 `subject_splits.json`。
  此名单约束全部 222034 张源图；同一司机所有帧、所有视角同组。
- 每司机每视角 AC5/6/7/8 各取 3 个时间分位中点帧，AC1/2/3/10/11/12/13/14/15/16 各取 1 帧。
  AC4 GPS 与 AC9 拍照暂不采样；共 2200 张，train 1540 / val 220 / test 440。
- train 1540 张已用最新 best.pt、640 生成候选框（仅 26 张有 >=0.5 的预填框）；
  全部仍待人工审核，没有自动接纳伪标签。val/test 没有模型预填。
- 原 State Farm 452 张独立 eval 单独保留，原 716 文件快照核对通过；不用于训练。
- 新旧选样的司机与 SHA-256 跨划分泄漏检查通过，见 `audit.json`。

这是待标注候选集，**没有可直接训练的 data.yaml，不能把未审核/无框图片当背景训练**。
第一批 `review/train/train_01/` 280 张，覆盖 35 位司机、两个视角、四个手机动作。
审核后需在 `review_status.csv` 明确 positive/background/exclude，默认 pending。
源正样本无框只可排除；源背景允许人工纠正为正样本。JSON 修改本身不代表复核完成。

新增脚本 `prepare_multiview.py`、`export_multiview.py`，现有输出拒绝覆盖。
导出要求明确复核完成记录、完整已审核 val 和两类+背景的新 train；未审核样本不导出。
test 完整审核前不写入训练配置；test 不用于选模或调阈值。验证用 3MDAD 独立 val，
不能再把旧 seed 拟合检查当独立验证。9 个数据安全单测及实际拒绝未审核导出的检查已通过。
本次未训练、未更换本机服务模型；当前可训练集及最新权重仍是第二轮 State Farm 版本。
3MDAD 许可为 CC BY-NC-ND 4.0，教育/研究、非商业用途。

## 9. 2026-10-10 混合训练（已完成）

用户指定 `gemini38flash_3mdad_v1/review_dataset` 与 State Farm 重新训练，随后说明
“我应该是刚修正完，你可以看下修正的时间确认一下”。已核对六个训练批次均有内容修改，
训练最后保存 20:03:34；val 连续保存 20:03:44–20:07:56，与用户完成说明一致。
原始 JSON/CSV 未修改；在 `gemini38flash_3mdad_v1/training_review_snapshot_20261010/`
记录 train/val 的复核决策，test 仍 pending，不把时间戳本身等同于人工真值。

已导出 `selftrain_multiview_gemini_reviewed_20261010/`：train 2952 张
（原 State Farm 1534 + 3MDAD 1418），val 为独立 5 位 3MDAD 司机的 200 张。
无框源正样本排除 train 122、val 20，不能视为背景。val 仅覆盖原 120 张源正样本中的 100 张，
指标报告必须说明筛选范围；3MDAD test 不用于本次训练选模。State Farm 独立 eval 保持不变。
用户说明、哈希、时间与决策见导出目录的 `human_review_receipt.json`、`review_completion_evidence.json`。

运行 `runs/multiview_gemini_reviewed_20261010_yolo11n/` 已启动：从原第二轮 best.pt 继续，
YOLO11n、640、batch 16、MPS、最多 30 轮、patience 10。实际参数见 args.yaml。
Ultralytics 扫描 train 2952 / val 200，0 损坏；当前状态见导出目录 `training_status.json`、
`training.log` 与运行目录 `results.csv`。未更换本机测试服务模型；原最新权重仍保留。

2026-10-10 约 21:19 已正常完成全部 30 轮（约 65.4 分钟），进程已退出，best.pt 来自第 27 轮。
新权重：`yolo_phone/runs/multiview_gemini_reviewed_20261010_yolo11n/weights/best.pt`。
最终复验 200 张 val：P 0.936 / R 0.789 / mAP50 0.914 / mAP50-95 0.580；
texting mAP50 0.883、calling 0.944。只代表筛选后的验证集，未包含被排除的 20 张源正样本。
尚未进行 3MDAD 独立 test 或新模型 State Farm 独立 eval；本机服务模型未切换。
后续最新训练权重以上述混合模型为准，第 3/5/6 节第二轮路径与指标为历史基线。

## 10. 2026-10-10 混合模型留出图片测试

用户要求使用测试集，已固定第 27 轮 best.pt，640、conf=0.5，完成全部 3MDAD test 440 张
（10 位司机）及 State Farm 独立 eval 452 张。输出 `yolo_phone/test_multiview_20261010/`，
脚本 `evaluate_multiview_holdout.py`。未排除 49 张无框测试正样本；没有测试调参或选模。

3MDAD 源整图类别：texting 82/120，calling 90/120，背景误报 14/200。
正面 texting 29/60、calling 48/60、背景误报 9/100；
侧面 texting 53/60、calling 42/60、背景误报 5/100。背景 14 张误报中 13 张为 calling。
State Farm：texting 96/96、calling 90/92、背景误报 0/264。
这些是源动作整图诊断，不是检测 mAP；test 审核状态仍 pending，没有自动接纳未确认检测框。
源图/标注/模型未改，司机与像素哈希隔离通过。本机服务模型仍未切换。

2026-10-10 用户要求切换最新模型，本机服务已改用混合模型第 27 轮 best.pt，
默认权重同步更新于 local_demo/server.py，重启后权重 SHA-256 与测试报告一致。
/health 和 /api/predict 冒烟验证通过；实际地址见 local_demo/runtime.json。

## 11. 2026-10-12 官方起点 100 轮权重测试

用户发来 100 轮曲线并要求测试，定位为 `runs/multiview_official_resume100_20261011_yolo11n/`。
该实验从官方 yolo11n.pt 起点训练，后从已完成 66 轮的检查点续训到总计 100；
完整过程见 `experiments/official_resume100_20261011/README.md`。best.pt 为第 79 轮，
SHA-256 `6607c22b48553ddc3ecf432905f87ef87a1b7b13c08bd9c6c6d4914fc3b37c76`。
验证 mAP50 0.91080、mAP50-95 0.60045。类别和加载正常；原训练清单与全部图像/标签哈希一致。

本次用 best.pt，640、conf 0.5，固定测试相同 892 张图片，结果在 `test_official_resume100_20261012/`。
3MDAD texting 86/120、calling 105/120、背景误报 24/200；
正面 31/60、55/60、11/100；侧面 55/60、50/60、13/100。侧面 calling 有 1 张只出现 texting 错类框。
State Farm texting 96/96、calling 91/92、背景误报 2/264。
旧混合第 27 轮对应 3MDAD 82/120、90/120、14/200；State Farm 96/96、90/92、0/264。
本次打电话命中提升但背景误报增多，正面 texting 改善有限。
均为源整图类别诊断，不是检测 mAP；49 张无框测试正样本仍计入。
测试集已在前期开发中查看，现应视为固定留出集回归对照，而非完全未见的最终评估。
本次没有调阈值或依据 test 挑其他权重，也没有切换本机服务。

2026-10-12 用户明确要求切换网站权重，本机网站已切换为官方起点 100 轮实验的第 79 轮 best.pt。
默认权重同步更新 local_demo/server.py，重启后的权重哈希与本次测试报告一致；
首页、/health 和 /api/predict 均验证通过。网址以 local_demo/runtime.json 为准。

## 12. 2026-10-21 测试集人工审核与人工框评估

失败分析：官方 100 轮模型的 3MDAD 测试漏检集中在正面 AC6（27/29 张正面 texting 漏检），
以及侧面 AC8。训练集中正面 AC6 仅 48 张，侧面 AC8 仅 50 张，其他组合约 100 张；
val 正面 AC6 仅 2 张。部分漏检图中手机完全不可见，现有整图指标把它们计为漏检。
用户选择先补测试集人工框：
- `test_review_3mdad_20261021/` 存审核前基线（440 个 JSON 哈希，均 pending 未修改）、
  `exclusions.csv` 和审核说明；生成脚本为 `prepare_test_review.py`。
- 用户在原 `gemini38flash_3mdad_v1/review_dataset/review/test/` 中审核。
- 新脚本 `evaluate_reviewed_holdout.py` 以人工框为真值，计算全部、正面、侧面三组 mAP，
  以及 @0.5 图像级的类别命中和定位命中（IoU≥0.5）。
- 源手机动作无框的图记为 not_visible 单列，不作背景；`--labels-only` 不跑模型。
- 权重事先固定为官方 100 轮 e79 和混合 e27。
- 已用已审核 val 复现训练 mAP（0.9108/0.6003），新增 2 个单测，共 11 个通过。
用户确认 440 张均已逐张看过；有 6 个 JSON 相对基线修改。
助手指出 6 张 AC8 手机疑似可见，用户决定不补框（“手机不明显”）。
审核结果：可见正样本 192（texting 98 / calling 94）、背景 200、不可见 48。
结果在 `test_reviewed_eval_20261021/`。官方 100 轮 e79 的指标如下：
- 检测 mAP50 0.919、mAP50-95 0.536；正面 0.871、侧面 0.956。
- 正面 texting AP50 0.790，侧面 0.955。
- @0.5 图像级：texting 84/98、calling 89/94、背景误报 24/200。
- 正面 AC6 可见 9 张只命中 1 张，另有 21 张不可见。
混合 e27：mAP50 0.910、mAP50-95 0.545；@0.5 texting 81/98、calling 81/94、背景误报 14/200。
类别命中基本都定位正确。主要问题是正面左手打字的漏检，以及手靠近脸的动作（AC12/14/15/16）误报。

2026-10-21 补测 150 轮实验 `runs/multiview_official_resume150_20261012_yolo11n/`。
该实验从 100 轮实验 e96 恢复原优化器状态，patience=0 跑到 150；val 未超过 e79，
其 best.pt 与 100 轮 e79 张量完全相同。第 150 轮 last.pt 的结果见 `test_reviewed_eval_resume150_20261021/`：
- 人工框测试：mAP50 0.914、mAP50-95 0.540；texting 84/98、calling 89/94，与 e79 相同；
  背景误报 10/200（e79 为 24/200）。
- val：mAP50 0.842（e79 0.911）；背景误报 4/99（e79 8/99）；texting 38/47、calling 46/54。
网站模型未切换；是否切换须依据 val，不依据 test。

## 13. 2026-10-21 项目清理

用户全选清理方案，详见 `yolo_phone/archive/cleanup-2026-10-21.json` 与 `archive/README.md`。
- 移入专用废纸篓文件夹（尚未清空）：
  - 32 个中间检查点；
  - 低学习率 150 run；
  - `open_vocab_3mdad_v1`；
  - `__pycache__`、`.DS_Store`。
- 移入 archive：
  - `experiments/official_low_lr150_20261012` → `archive/experiments/`；
  - 第 10、11 节的旧报告及官方起点测试报告 → `archive/reports/`。
- 项目从约 1.3G 降到约 486M（不含 .venv）。
- 保留：所有 run 的 best/last；官方 yolo11n.pt；全部人工审核数据与评估结果。
  网站权重哈希核验不变。
- 首轮脚本误把低学习率 run 嵌套移入同名废纸篓目录，已在废纸篓内还原层级。
- `yolo_phone/README.md` 已重写为当前状态。
- 清理时发现本机网站进程（runtime.json 记录的 pid）已不在运行，与清理无关，未自动重启。

## 14. 2026-10-21 针对性补充候选（待人工审核）

用户同意按“补数据优先”继续优化。助手更正了此前的误判：官方起点 70 轮实验前 60 轮已开 mosaic，
val 从第 20 轮起停在 0.90–0.92。用户选择暂不做新的训练配置对照，等补充数据审完后再训练。

`yolo_phone/targeted_3mdad_round2_20261021/` 由 `prepare_targeted_round.py` 生成，共 725 张待审核：
- train 正面 AC6 280 张（35 司机 × 8 帧）、侧面 AC8 105 张；
- val 正面 AC6 40 张；
- train 困难背景 300 张：e79 在 94035 张 train 背景动作帧中有 5972 张误报 ≥0.5，
  按“司机 × 视角 × 动作”分散抽取。
- 只有 train 正样本有模型候选框（conf≥0.25），没有自动接受；test 司机未读取，隔离检查通过。
- 审核规则同测试集：手机不可见或不明显则不画框，此类源正样本导出时排除。
  决定由框推导，需要用户的完成确认；新增 1 个单测后共 12 个通过。

## 15. 2026-10-21 针对性补充导出与训练（已完成）

用户说“审完了”。核对结果：正样本批次修改 151 个 JSON；hardneg 300 张未改且全空。
助手标出 13 张直接接受预填、但手机不明显的框，用户回复“2”，全部写入
`targeted_3mdad_round2_20261021/exclusions.csv` 排除。
由 `export_targeted_round.py` 导出 `selftrain_multiview_targeted_round2_20261021/`：
- train 3449 张：原 2952 + 新增 300 困难背景、45 calling（侧面 AC8）、152 texting（正面 AC6）。
- val 212 张：原 200 + 12 张正面 AC6 texting。无框源正样本排除，不作背景。
- 司机及 SHA-256 隔离检查（含 3MDAD test）通过；确认原话写入 `human_review_receipt.json`。

旧权重在新 val 上（conf 0.001、iou 0.7）：e79 mAP50 0.894 / mAP50-95 0.581，
e150 last 0.821 / 0.517。新 val 与旧 val 指标不可直接比较。
训练 `runs/multiview_targeted_round2_20261021_yolo11n/`，配置同官方起点 70 轮实验，改为 80 轮，
2026-10-21 19:15 启动，预计 3–3.5 小时。计划和状态见
`experiments/official_targeted_round2_20261021/`。按新 val 选模，test 只做最终回归对照；网站模型未切换。

22:41 跑满 80 轮。best.pt 为第 51 轮（fitness 最高），SHA-256 `eb63ae94…`；跑 test 前已固定。
新 val @0.5 定位命中（`experiments/official_targeted_round2_20261021/val_compare/`，脚本 `val_compare.py`）：
- e79：mAP50 0.894 / mAP50-95 0.581；texting 43/59、calling 45/54、背景误报 8/99。
- 新 e51：0.913 / 0.573；texting 49/59、calling 42/54、背景误报 1/99；正面 AC6 14 张中命中 11 张（e79 为 7 张）。
- 新 e80 last：0.924 / 0.542；texting 46/59、calling 48/54、背景误报 1/99。
test 回归 `test_reviewed_eval_targeted_round2_20261021/`（e79 对 e51）：
- mAP50 0.919→0.937、mAP50-95 0.536→0.569；正面 0.871→0.931，侧面 0.956→0.931。
- @0.5：texting 84→85/98，calling 89→85/94，背景误报 24→5/200，不可见出框 19→11/48。
- 正面 AC6 可见 9 张命中 1→3。calling 少的主要是正面 AC7，其 AP50 反而升高（0.952→0.981），
  多为置信度降到 0.5 以下。阈值只能依据 val 调，不能依据 test 调。网站模型尚未切换。

2026-10-22 用户选择“先做 2”：在 val 上为 e51 定阈值。规则事先写在
`experiments/official_targeted_round2_20261021/threshold_select.py`：在 0.20–0.60 间每 0.05 取一个阈值，
计算“两类定位命中 − 背景误报”，取最大值，平分时取高阈值。结果在 `threshold_select/`。
- val 曲线很平（0.20–0.50 得分 90–91），选出 0.35：texting 49、calling 45、误报 3/99（0.5 为 49/42/1）。
- 选定后 test 只算一次（用已保存的 conf≥0.1 原始预测）：@0.35 texting 85/98、calling 88/94（定位）、
  背景误报 9/200、不可见出框 13/48；@0.5 为 85、84、5、11。e79@0.5 为 82、89、24、19。
当时网站模型和默认阈值均未改。

2026-10-22 用户要求“切换”。核对发现 00:41 已有改动（非本会话所为，来源未知）：
`local_demo/server.py` 默认权重改为新 e51 best.pt，默认阈值 0.35；`index.html` 滑块默认 0.35，
服务已用新权重重启（pid 以 runtime.json 为准）。本会话核验：
- 权重 SHA-256 `eb63ae94…` 与评估一致；
- /health 返回 default_confidence 0.35，首页滑块为 0.35；
- 用 val 图片调用 /api/predict 正常返回检测框。

## 16. 2026-11-02 项目结构整理

用户全选四项，记录与逐文件 SHA-256 见 `yolo_phone/archive/cleanup-2026-11-02.json`。
- 移入 `archive/data/`：`seed_23train_reviewed`、`selftrain_23train_round2`、`review_23train_round1`、
  `remaining_23train_round2`、`validation_23train_round2`；`SPLIT23_ROUND2.md` 移入 `archive/docs/`。
- 移入 `archive/scripts/` 的 6 个旧脚本：`prepare_split_review`、`merge_split_review`、
  `compare_split_validation`、`pseudo_label_remaining`、`evaluate_multiview_holdout`、`test_external_texting`。
  `continue_split.py` 被现行脚本导入，未归档。
- 移入 `evals/`：3 个 `test_reviewed_eval_*` 和 `external_checks/`。
- `__pycache__`、`.DS_Store` 移入废纸篓 `taishan-cleanup-2026-11-02-e8ed97e4`（尚未清空）。
- 改了 27 个文件里的路径，原版在 `archive/config-originals/2026-11-02/`：
  - 被移动目录及两个旧 selftrain 归档里的 data.yaml；
  - 评估目录 `yolo/` 下的 yaml/txt；
  - `prepare_multiview.py`、`train_seed.py` 改用 `artifact()`；
  - `threshold_select.py` 和实验 README。
- 未改：训练集 manifest、审核回执、评估 JSON 内的绝对路径，它们是历史记录，按清理 JSON 映射定位。
- 核验：16414 个移动文件内容一致，软链接全部可解析，State Farm 716 文件 eval 快照通过；
  12 个单测通过（须在 `yolo_phone/` 下运行），网站权重哈希不变。整理时本机网站未在运行。

2026-11-02 用户随后要求“用不到的脚本啥的帮我删掉”，选择两项，移入废纸篓
`taishan-delete-2026-11-02-57b5cd98`（尚未清空，可恢复），记录见 `archive/cleanup-2026-11-02-delete.json`：
- 第 15 节针对性训练 run 的 16 个中间检查点 epoch0–75.pt（324 MiB），删后不能从中间轮次续训；
  best.pt（e51，`eb63ae94…`）与 last.pt 哈希核验不变。
- `archive/scripts/` 全部 16 个旧脚本及空目录 `archive/scratch/`。
保留：顶层全部现行脚本（含 `check_validation.py`、`prepare_dataset.py`、`prepare_test_review.py`）、
experiments 中的 run/train 记录脚本。项目（不含 .venv）约 544M。

## 17. 2026-11-14 Git 基线与统一当前配置

用户要求先做 Git 基线，再“接着做”统一配置。
- 初始提交 `6213ffdf`（master）：跟踪代码、文档、人工审核 JSON、标签、manifest、回执与评估记录。
  不跟踪权重、jpg（含原始数据软链接）、`.cache`、`source_inventory_3mdad.csv`、`mining_scores.jsonl`、
  `training.log`、汇报导出物、`runtime.json`；规则在根 `.gitignore`。
  原 `yolo_phone/.gitignore` 会忽略 `runs/`、`dataset_*/`、`archive/data/seed/`，已删除并合并。
- 新增 `yolo_phone/config/current.yaml` 与 `current_config.py`，作为当前训练集、网站权重（含 SHA-256）、
  阈值 0.35、imgsz 640、NMS IoU 0.5 的唯一来源。网站服务与页面滑块、`train_seed.py`、
  `check_validation.py` 的默认值改读此文件；权重哈希不符时拒绝启动。`--conf` 默认 0.5 未改，以便和历史结果对照。
- 类别统一引用同一份 `NAMES`（`prepare_dataset`、`prepare_multiview`、`check_validation`、server），现位于 `core.labels`。
- 各轮专用脚本的默认路径保持原样，属于历史复现记录。
- 新增 `test_current_config.py`，共 16 个单测通过。网站冒烟验证通过：/health 返回 0.35 与 `eb63ae94…`，
  /api/predict 正常，页面滑块显示 0.35。验证后停止服务，恢复为原先未运行的状态。

2026-11-14 用户再次说“接着做”，完成架构建议第 3 项：抽出 `yolo_phone/core/` 包。
- 函数原样搬入，未改逻辑：
  - `core.io`：csv_rows、write_csv、write_json、digest；
  - `core.labels`：NAMES、3MDAD 的 POSITIVE/BACKGROUND、json_to_yolo、validate_label；
  - `core.splits`：EVAL_DRIVERS、split_subjects、select_frames、check_disjoint、snapshot、check_snapshot；
  - `core.metrics`：ground_truth、categorize、iou、image_status、summarize；
  - `core.paths`：BASE、artifact；`core.config`：原 `current_config.py`。
- 现行脚本、网站服务和单测改从 core 导入。删除 `project_paths.py` 和 `current_config.py`；
  `continue_split.py`、`prepare_multiview.py`、`evaluate_reviewed_holdout.py`、`annotation_io.py` 仍导出原名称，
  experiments 历史脚本的导入不需要改。`check_validation.py` 的重复 csv_rows/val_snapshot 改用 core。
- 单测可在项目根运行：`./.venv/bin/python -m unittest discover -s yolo_phone -p 'test_*.py'`，16 个通过。
- 核验：
  - 全部脚本及 val_compare/threshold_select 均能导入，State Farm eval 快照通过；
  - 用重构后代码 `--labels-only` 重跑 test：审核决策 440 行、标注哈希、类别计数与 10-21 结果完全一致；
  - 用 core.metrics 从 10-21 逐图结果重算 e79、e27 的 @0.5 图像级汇总，与历史 summary.json 一致。

2026-11-14 用户第三次说“接着做”，完成架构建议第 4 项：统一训练与导出入口。
- 新增 `yolo_phone/train.py --plan <plan.yaml> [--dry-run]` 与模板 `experiments/plan_template.yaml`：
  - 超参只写在计划的 `train:` 块，原样传给 Ultralytics；
  - imgsz 取 config（640），data/project/name/imgsz/model/resume 不许写在 `train:` 里；
  - 起点权重须与计划中的 SHA-256 一致，data.yaml 类别须与固定 id 一致，运行目录已存在则拒绝；
  - 一个计划只对应一次训练，输出 `resolved_plan.json`（含 git 提交与是否有未提交改动）、`status.json`、`result.json`。
  - 用模板（参数同第 2 轮）试跑：最终 19 个训练参数与 `official_targeted_round2_20261021/train.py` 逐项一致。
- `export_targeted_round.py` 去掉写死的第 2 轮信息：`--base`、`--round` 改为必填，新增 `--test-manifest`，
  类别与 data.yaml 改由 NAMES 生成。按第 2 轮原始输入重跑到临时目录，与现有
  `selftrain_multiview_targeted_round2_20261021/` 的 manifest（3661 行）、标签、509 个审核 JSON、
  图片链接、summary 与审核回执完全一致。`export_multiview.py` 是首轮的整目录导出，用途不同，保留。
- `prepare_targeted_round.py` 的选样计划（POSITIVE_PLAN、挖掘权重）仍是第 2 轮专用，下一轮按需求再参数化。
- 新增 `test_train_plan.py`，共 21 个单测通过。
- **轮次标签更正**：网站权重 `eb63ae94…` 实为第 52 轮，不是第 51 轮。
  - 证据：其 val 复算 mAP50 0.9133 / mAP50-95 0.5732（`val_compare/report.json`），
    对应 `results.csv` 第 52 轮（0.9133 / 0.5738）；第 51 轮为 0.9275 / 0.5724。
  - 原因：Ultralytics 8.4.172 保存 best.pt 只看 mAP50-95，第 52 轮最大；
    旧 `run.py` 用 0.1×mAP50 + 0.9×mAP50-95 公式记录最佳轮次，算出第 51 轮。
  - 权重文件及所有评估都基于实际文件，结论不变，只是标签差一轮。
  - 第 15 节等历史记录中的“e51”保留原文，README 与 config 已注明。
  - 其他 run 两种规则选出的轮次相同，混合 e27 一致。

2026-11-14 用户第四次说“接着做”，完成架构建议第 5 项的登记表部分：新增数据集登记表 `yolo_phone/config/datasets.yaml`。
- 共 32 条：8 个现行/历史数据集、多视角集内的 State Farm eval 副本 `eval_statefarm`、23 个 `archive/data/` 目录。
  每条记录路径、类型、状态（active/protected/historical/archived）、上游来源（parents）和 manifest SHA-256。
- 新增 `core/registry.py`。
  - `config/current.yaml` 的 `dataset` 改为登记表 id `train_targeted_round2`；
  - 各脚本写死的数据集目录改为按 id 查找；
  - `artifact()` 改为只查登记表，未登记即报错，不再静默回退到归档目录。
- 新增 `test_dataset_registry.py`，检查以下几项，共 26 个单测通过：
  - 登记路径存在、manifest 哈希与磁盘一致；
  - 磁盘上所有含 manifest 的目录和归档目录都已登记；
  - 来源关系无循环；当前训练集为 active。
  - 首次运行即发现未登记的 `multiview_statefarm_3mdad_v1/eval_statefarm`，已补登记为 protected。
- 核验：
  - 全部脚本及 experiments 中的 val_compare、threshold_select 均能导入；
  - labels-only 重跑 test 的审核决策与 10-21 结果逐字节一致；
  - 训练计划试跑解析出同一 data.yaml。
- 未做：把数据集目录实际移入 `data/`。登记表建好后，移动只需改 path 和 data.yaml，留待用户决定。

2026-11-14 用户选择“移进 data/”：7 个现行数据集目录从 `yolo_phone/` 顶层移入 `yolo_phone/data/`，
记录与移动前逐文件 SHA-256、链接目标见 `archive/cleanup-2026-11-14-move.json`。
- 移动前确认：项目内没有软链接指向这些目录；它们内部的 23022 个链接都指向 `~/Downloads` 原始数据或
  `archive/data`，移动后不受影响。没有运行中的训练或网站进程。
- 修改：
  - 3 个 data.yaml 的绝对 path；登记表 9 个 path；
  - `threshold_select.py`、`val_compare.py` 改按登记表 id 定位；`official_resume150` 的 eval 快照路径；
  - 训练计划模板，以及 `test_dataset_registry.py` 改为遍历 `data/` 下的嵌套 manifest。
  - 原版在 `archive/config-originals/2026-11-14/`。
- 未改：manifest、审核回执、评估 JSON、experiments plan.json、runs/*/args.yaml 中的绝对路径，
  它们是历史记录，按移动记录定位。Ultralytics `.cache` 下次读取时自动重建。
- 核验：
  - 47468 个条目中只有 3 个 data.yaml 按计划改动，其余内容与链接目标不变，链接全部可解析；
  - 26 个单测通过，State Farm eval 快照通过；
  - labels-only 重跑 test 审核决策逐字节一致；按第 2 轮输入重跑导出，与现训练集一致；
  - 当前权重在新路径 val 上 mAP50 0.9133 / mAP50-95 0.5732，与 10-21 结果一致。

2026-11-14 用户第六次说“接着做”，完成架构建议第 6 项：原始数据路径改为可配置。
- 新增 `config/sources.yaml` 与 `core/sources.py`：
  - 每个原始数据源记录 `recorded`（清单与软链接中的原绝对前缀，不改）和 `root`（本机位置，可用 `STATEFARM_ROOT`、`MDAD_ROOT` 覆盖）。
  - `localize()` 读取原图时把 recorded 前缀换算到 root；数据未移动时结果不变。
- 改读配置：
  - `prepare_dataset.py`、`prepare_multiview.py` 的 `--source` 默认值改读配置，原先写死 `/Users/.../Downloads`；
  - `prepare_multiview`、`prepare_targeted_round`、`export_targeted_round` 读原图、预测、建链接前先 `localize`；
  - 清单里记录的值不变。
- 新增 `relink_sources.py`，默认只预览；`--apply` 才改写，并写记录到 `archive/relink-*.json`；新目标缺一个就整体拒绝。
  - 当前预览：两个原始数据源都无需改写；`--internal-relative` 可改写 `archive/data` 里 665 个项目内绝对链接，未执行。
  - 把 MDAD_ROOT 设为不存在的位置时正确拒绝，未改动文件。
- data.yaml 的 `path:` 保持绝对：Ultralytics 8.4 把相对 path 接到自己的数据目录下。改为单测检查 path 与所在目录一致。
- 新增 `test_sources.py`，`test_dataset_registry.py` 加 data.yaml 检查，共 32 个单测通过。
  按第 2 轮输入重跑导出，manifest 与 3661 个链接目标和现训练集一致。
- 随后用户要求处理项目内绝对链接：已用 `relink_sources.py --internal-relative --apply` 将 `archive/data` 中 665 个
  指向项目内部的绝对链接改为相对链接（其中 65 个是 git 跟踪的 JSON 链接），记录在 `archive/relink-20261114-163359.json`。
  核验：全部 63907 个链接改写前后解析到同一文件、无失效；项目内已无绝对内部链接；32 个单测通过。
  其余链接指向 `~/Downloads` 原始数据，仍为绝对路径，由 `config/sources.yaml` 与 `--source` 模式处理。

2026-11-14 用户要求“这些脚本现在如果有没用的就删掉，或者说整理的干净一点”：
- 删除（`git rm`，可从历史找回）：
  - `annotation_io.py`、`continue_split.py`：兼容转发；
  - `train_seed.py`：已被 `train.py --plan` 取代。
  - experiments 中 `threshold_select.py`、`val_compare.py`、`official_resume150/run.py` 改从 core 导入，
    原版在 `archive/config-originals/2026-11-14b/`。
  - `archive/experiments/official_low_lr150_20261012/run.py` 仍导入已删模块，属归档记录，不再运行。
- 移入 `builders/`（附 README 对照登记表 id）：`prepare_dataset`、`prepare_multiview`、`export_multiview`、`prepare_test_review`。
  脚本开头加入 yolo_phone 到导入路径；`prepare_dataset` 默认输出改为 `data/dataset`。
- 移入 `tests/`：5 个单测文件；运行命令改为 `discover -s yolo_phone/tests -t yolo_phone`。
- 顶层只留 6 个现行入口。核验：32 个单测通过；10 个脚本 `--help` 均可启动；3 个实验脚本可导入；无残留导入。

## 18. 2026-11-16 针对性补充第 3 轮候选（待人工审核）

核查：最新训练 `args.yaml` 中 `fliplr: 0.5` 已开启，正面 AC6 漏检不是缺翻转增强所致。
用户同意后，用新脚本 `yolo_phone/prepare_targeted_round3.py`（旧 `prepare_targeted_round.py` 未改）
以当前网站权重 e52、阈值 0.35 生成 `data/targeted_3mdad_round3_20261116/`，已在 `config/datasets.yaml` 登记为 `targeted_round3_review`。
- 只读 3MDAD train 司机，val/test 未读取（val 保持不变）；前两轮已选帧排除；司机与 SHA-256 隔离检查通过。
- hardpos 144 张：正面 AC6 中 e52 未报 texting 的帧（3932 中漏 1224），33 位司机，每人 ≤6 帧；51 张有 conf≥0.1 预填。
- hardneg 400 张：AC12/14/15/16 两视角中 e52 误报 ≥0.35 的帧（36674 中 1575），35 位司机。
- 无自动接受标签。审核规则同第 15 节，见该目录 README。尚未导出、未训练。

### 18.1 第 3 轮审核与导出（2026-11-16 完成）

用户 2026-11-16 17:08–17:24 完成 544 张人工审核，回执在
`data/targeted_3mdad_round3_20261116/`（`review_status.csv`、`human_review_receipt.json`）：
- hardpos 144 张：5 张留框作正样本、139 张排除（手机确实看不见）；
- hardneg 400 张：全部确认是干净背景；
- 用户提到"我去掉了"的 4 张预填框（SUB4ACT6F15/35、SUB10ACT6F12、SUB25ACT6F98）已复核不在 JSON 中。

导出 `data/selftrain_multiview_targeted_round3_20261116/`：
- train 3854（原 3449 + 400 困难背景 + 5 texting）/ val 212（**与第 2 轮逐字节相同**）；
- 规则同前两轮：有框 → 正样本；hardpos 无框 → 整张排除；hardneg 无框 → 背景；
- 司机与 SHA-256 隔离检查含 3MDAD test，通过。
- 已在 `config/datasets.yaml` 登记 `train_targeted_round3`（status active）。
- `config/current.yaml` **未改**，仍指向第 2 轮 e52 权重（网站模型不因候选数据自动切换）。

## 19. 2026-11-16 迁移到 Windows / RTX 5080 训练

用户有一台 RTX 5080 的 Windows 主机，希望在那上面跑训练。

**发现的问题**：`data/selftrain_multiview_targeted_round3_20261116/images/` 下 4066 个条目
**全部是绝对路径软链接**（2532 张指向 `~/Downloads/3MDAD`、1534 张指向
`~/Downloads/state-farm-...`），拷到 Windows 会全部失效，Ultralytics 会报 0 张图。
另外权重 `*.pt` 被 gitignore，无法靠 git 传递。

**做法**：新增 `transfer/yuAn-windows/`，产出可脱离本机独立使用的训练包。
- `make_package.py`：按 manifest 逐张 `copyfile` 解引用软链接，用 manifest 的
  `image_sha256` 校验。结果 4066 张全部一致，打包 154 MB。
- `weights/`：`yolo11n_official.pt`（sha256 `0ebbc80d…`，训练起点）、
  `e52_best.pt`（sha256 `eb63ae94…`，只作对照）。
- `train_windows.py`：独立训练入口，规则与 `yolo_phone/train.py` 一致
  （计划驱动、哈希校验、拒绝覆盖、result.json 用 mAP50-95 选 best）。
  额外处理：Ultralytics 8.4 会把 data.yaml 的相对 `path` 接到自己的 datasets 目录、
  且 `path: .` 依赖当前工作目录，所以运行时生成 `data.resolved.yaml` 写入绝对路径。
- `plan_round3.yaml`：超参与 `official_targeted_round2_20261021` 逐项一致，
  仅 `device: 0`（CUDA）、`workers: 4`。起点仍是官方 yolo11n.pt，保证与第 2 轮可对照。
- `README.md`：Windows 环境搭建（5080 是 sm_120，必须 cu128 以上轮子）、dry-run、
  训练、取回结果、调参与故障排查。

**核验**：在本机用 1 轮 / batch 8 实跑整个包，成功读取 3854 张 train、212 张 val，
走完训练+验证+写 `result.json`，验证后已清理测试产物。dry-run 输出的 manifest 哈希
`fd01bbb6…` 与 `config/datasets.yaml` 一致。zip 完整性测试通过，3854/212 张图片数量正确。
随后补充 Windows 一键配置与校验脚本 `setup_env.bat`、`setup_env.ps1`、`verify_env.bat`、
`verify_windows.py` 并更新 `yuAn-windows.zip`。

### 19.1 第 3 轮训练结果、评估与切换（2026-11-16 完成）

用户在 Windows / RTX 5080 上跑完 80 轮（耗时 1259.9 s ≈ 21.0 分钟；超参与第 2 轮逐项一致），
产物归位至 `yolo_phone/runs/multiview_targeted_round3_20261116_yolo11n/`，并建档于
`yolo_phone/experiments/official_targeted_round3_20261116/`。经用户确认删除 `epoch0.pt`–`epoch75.pt`
中间检查点（保留 `best.pt` 与 `last.pt`）。

- **`best.pt` 为第 78 轮**（SHA-256 `b9a3dad9…`，同时为 `mAP50-95` 与 `mAP50` 最高轮）。
- **同 val 对比（212 张，`val_compare/`）**：第 3 轮 `e78` vs 第 2 轮 `e52`：
  - 总 `mAP50` `0.913 → 0.952`（正面 `0.849 → 0.920`、侧面 `0.973 → 0.986`），`mAP50-95` `0.573 → 0.572`。
  - 因新增 400 张困难背景后打分更克制，@0.5 下 val 背景误报降为 `0/99`（e52 为 1/99），texting 42/59、calling 45/54。
- **val 阈值选择（`threshold_select/`）**：沿用 `0.20..0.60` 规则，全区间 `val` 背景误报均为 `0/99`，
  选出 **`0.20`**（得分 **99**：texting `47/59`、calling `52/54`、误报 `0/99`；第 2 轮最高得分 `91` @ `0.35`）。
- **留出集最终回归（选好后仅跑一次）**：
  - 3MDAD 人工框 `test`（440 张，`evals/test_reviewed_eval_targeted_round3_20261116/`）：
    `mAP50` `0.937 → 0.942`、`mAP50-95` `0.569 → 0.583`（正面 `mAP50-95` `0.678 → 0.683`、侧面 `mAP50` `0.931 → 0.960`）；
    图像级定位命中 `@0.20`：texting `84/98`（正面 `32/39`）、calling `83/94`、背景误报 `6/200`（e52 `@0.35` 为 `9/200`）、
    不可见出框 `11/48`（e52 为 `13/48`）；`@0.50`：texting `81/98`、calling `77/94`、背景误报 `2/200`、不可见 `9/48`。
  - State Farm 3 位独立司机（452 张，`evals/statefarm_eval_targeted_round3_20261116/`）：
    `@0.50`：texting `96/96`、calling `92/92`、背景误报 `0/264`；`@0.20`：texting `96/96`、calling `92/92`、背景误报 `1/264`。
- **线上切换**：`config/current.yaml` 已更新为 `dataset: train_targeted_round3`、`e78 best.pt`（`b9a3dad9…`）与 `confidence: 0.20`；
  `config/datasets.yaml` 同步将 `train_targeted_round2` 与 `targeted_round3_review` 标为 `historical`。

## 20. 2026-11-17 第 4 轮可见正样本补充候选（待人工审核）

第 3 轮训练曲线中 `BoxR_curve.png` 在中高置信度段出现明显斜坡下滑（第 3 轮仅新增 5 张 `texting`，却新增 400 张困难背景，
导致 3MDAD 训练集正负比失衡：`background 1398` vs `texting 515` / `calling 407`，模型整体打分偏保守）。

用户选择按“补回可见正样本比例”推进，由新脚本 `yolo_phone/prepare_targeted_round4.py` 以当前网站权重 `e78`（`b9a3dad9…`）、
阈值 `0.20` 生成 `data/targeted_3mdad_round4_20261117/`，已在 `config/datasets.yaml` 登记为 `targeted_round4_review`：
- 只读 35 位 3MDAD `train` 司机（36297 帧未选过的 AC5/6/7/8 帧），`val`/`test` 未读取；已选 5003 帧排除，司机与 SHA-256 隔离检查通过。
- 共选出 **524 张**正样本候选，分两批存放：
  - `pos_texting_01`（245 张）：`front/AC5` 70、`side/AC5` 70、`side/AC6` 70、`front/AC6` 35；
  - `pos_calling_01`（279 张）：`front/AC7` 70、`front/AC8` 70、`side/AC7` 70、`side/AC8` 69。
- 选样策略：6 个高可见度组合每司机选 2 帧（间隔 ≥15 帧，优先 1 帧 `0.20–0.70` 边界帧 + 1 帧时间分布帧）；
  高遮挡组合 `front/AC6`（最多 1 帧/人）与 `side/AC8`（最多 2 帧/人）仅从 `e78 ≥ 0.20` 帧中选取，避免再次选入大量无手机帧。
- 全 524 张均带 `e78 conf≥0.20` 预填框，无自动接受标签，待用户在 X-AnyLabeling 逐张复核后导出训练。

### 20.1 第 4 轮审核与导出（2026-11-17 完成，尚未训练）

用户 2026-11-17 13:01–13:11 完成 524 张人工复核，随后确认 `md_RGB1_SUB10ACT7F11` 仅保留 `texting` 框并要求导出但不开启训练：
- 审核结果：保留正样本 **469 张**、删空排除 **55 张**（不可见/虚警正样本，不作背景）；修改保存 71 个 JSON（含删除 55 张空框、修改保留 15 张，以及用户确认清理 `md_RGB1_SUB10ACT7F11` 重叠双框）。
- 导出 `data/selftrain_multiview_targeted_round4_20261117/`：
  - `train` **4323 张**（原 3854 + 新增 `222 texting` + `247 calling`）：全集 `background 1926 / texting 1244 / calling 1153`；其中 3MDAD 部分正面 `bg 736 / calling 345 / texting 391`、侧面 `bg 662 / calling 309 / texting 346`（正负比约 1:1）。
  - `val` **212 张**：与第 2、3 轮逐字节相同。
  - 司机及 SHA-256 隔离检查（含 3MDAD test）通过；回执写入 `human_review_receipt.json`。
- 已在 `config/datasets.yaml` 登记 `train_targeted_round4`（status active）。`config/current.yaml` **未改**，仍指向第 3 轮 `e78`；未开启训练。

### 20.2 第 4 轮 Windows / RTX 5080 训练包准备（2026-11-17 完成）

用户要求到 RTX 5080 上训练，已更新 `transfer/yuAn-windows/` 并重建自包含训练包 `transfer/yuAn-windows.zip`（179.24 MB，9564 个条目）：
- `make_package.py` 解引用软链接复制第 4 轮全部 `4535` 张图片与标签（`train 4323 / val 212`，打包体积 171 MB，SHA-256 全部一致）。
- 权重：`weights/yolo11n_official.pt`（起点，`0ebbc80d…`）与 `weights/e78_best.pt`（第 3 轮对照权重，`b9a3dad9…`）。
- 计划：`transfer/yuAn-windows/plan_round4.yaml` 与规范档案 `yolo_phone/experiments/official_targeted_round4_20261117/plan.yaml`
  （超参与第 2、3 轮逐项一致：`epochs: 80`、`batch: 16`、`device: 0`、`workers: 4`、AdamW `lr0: 0.001667`、`close_mosaic: 10`）。
- `verify_windows.py` 与 `setup_env.ps1` 已同步更新为第 4 轮 `manifest_sha256`（`e80d5915…`）、样本数（`4323 / 212`）与 `plan_round4.yaml`。
- 核验：`verify_windows.py --allow-cpu` 0 失败（全部 9070 个图片/标签 SHA-256 与权重哈希通过）；`train_windows.py --plan plan_round4.yaml --dry-run` 与 `yolo_phone/train.py --plan ... --dry-run` 均解析出一致超参；`zipfile -t` 完整性校验通过。

## 21. 2026-11-19 ～ 2026-11-26 场景 C 原型验证与 Phase 1 `phone_det_v0` 构建

针对现有双类端到端模型在跨场景（外部第 3 机位、手机实拍、前置摄像头）泛化偏弱的问题，开展**场景 C（通用单类 `phone` 检测器 + `yolo11n-pose` 几何规则）**验证与 Phase 1 重构，原有双类 `{0: texting, 1: calling}` 数据集与线上 `config/current.yaml`（第 3 轮 `e78`，`b9a3dad9…`）保持不变：

1. **零微调原型验证（2026-11-19）**：脚本 `yolo_phone/experiments/prototype_scenario_c_20261119/verify_scenario_c.py`，结果见同目录 `results/report.json`。
   - **关键结论**：`yolo11n-pose` 人体检出率 99.8%–100%，一旦检出手机，未调参的几何规则区分 `texting`/`calling` 准确率达 **98.3%–100%**（外部/State Farm）与 **85.4%–90.9%**（3MDAD）。
   - **外部跨场景 647 张**（去重 State Farm 后，含 `texting` 56、`calling` 79、背景 512）：线上 `e78@0.20` 仅 `26/56 + 34/79`（误报 `7/512`），而零微调 COCO `yolo11s + pose @0.25` 达到 `45/56 + 65/79`（其中手机竖拍子集 `calling 49/55`、误报 `1/367`）。
   - **零微调 COCO 短板**：`11n` 80 类容量摊薄、3MDAD 暗光斜持小手机漏检、外部 `other_activities` 拿深色水瓶误报，因此需要训练**单类 `phone` 检测器**。
2. **Phase 1 `phone_det_v0` 零人工成本训练集与训练包（2026-11-26）**：
   - `core/labels.py` 与 `train.py` 新增 `task: phone_det`（`PHONE_NAMES = {0: 'phone'}`），保留 `NAMES = {0: 'texting', 1: 'calling'}` 与 `task='behavior'` 默认行为；`tests/test_train_plan.py` 新增 3 项单测。
   - `builders/fetch_coco_phone.py` 从 HTTP 按需拉取 COCO 2017 子集至 `/Users/arc928/Downloads/coco2017_phone_subset/`（6,642 张，946.83 MB；已登记于 `config/sources.yaml` 的 `coco_phone`）：`train2017` 正样本 4,253 张（5,478 框，排除 550 张仅含 crowd/极小框的图）+ 困难负样本 2,000 张（人持水瓶/杯子/遥控器等，严格排除所有含 `cell phone` 标注的图）；`val2017` 正样本 189 张（228 框）+ 困难负样本 200 张。
   - `builders/build_phone_dataset.py` 组装 `yolo_phone/data/phone_det_v0_20261126/`（已登记为 `config/datasets.yaml` 的 `phone_det_v0`，`manifest_sha256` `22fc2c5a…`）：
     - `train` **8,179 张**（COCO 正样本 4,253 + COCO 困难负样本 2,000 + 复用 `train_targeted_round4` 纯车内背景 1,926）；
     - `val` **488 张**（COCO 正样本 189 + COCO 困难负样本 200 + 复用 3MDAD `val` 背景 99）；
     - 司机与 SHA-256 防泄漏核验通过（与 3MDAD `test` 440 张、State Farm `eval` 452 张、外部测试集 647 张均 0 重合）。
   - 训练计划 `yolo_phone/experiments/phone_det_v0_20261126/plan.yaml`（起点官方 `yolo11n.pt`，`epochs: 80`、`batch: 32`、`scale: 0.6`、`hsv_v: 0.5`）及 Windows / RTX 5080 自包含训练包 `transfer/yuAn-windows-phone/`、`transfer/yuAn-windows-phone-v0.zip` 已生成并校验通过，待 5080 训练后回传用 `verify_scenario_c.py --phone-model` 评估并指导 Phase 2 车内紧框补标。

### 21.1 Phase 1 `phone_det_v0` 训练归档与三基准验收（2026-11-27 完成）

- **训练与归档**：Windows / RTX 5080 跑完 80 轮（`batch 32`、耗时 1597.74 s ≈ 26.6 分钟），产物归位至 `yolo_phone/runs/phone_det_v0_20261126_yolo11n/`，档案见 `yolo_phone/experiments/phone_det_v0_20261126/`（`README.md`、`result.json`、`status.json`、`resolved_plan.json`）。`best.pt` 为第 **75 轮**（SHA-256 `0af9f03ad071b504…`，Ultralytics 矩形 val `mAP50 0.6324 / mAP50-95 0.4182`）。中间检查点 `epoch0`–`epoch70.pt` 及此前本地第 4 轮中断的 MPS 残留已移入废纸篓 `taishan-cleanup-2026-11-27-phone-v0`（可恢复）。
- **同口径 `val`（488 张）**：方形 640 `predict` 下，`v0 e75` 相比官方 `yolo11n`：`mAP50 0.5036 → 0.5792`、`mAP50-95 0.3582 → 0.3972`、`maxF1 0.5056 → 0.6160`，`@0.25` 小目标召回 **`15/76 → 37/76`**（略超官方 `11s` 的 `34/76`），验证单类专精有效释放 11n 容量。
- **三基准对比（`experiments/prototype_scenario_c_20261119/results_phone_v0/report.json`，搭配 `yolo11n-pose`）**：
  - 外部跨场景 `external_non_sf`（647 张）：`v0 @0.25` 命中 `39/56 texting + 59/79 calling`（bg_FP `32/512`，`@0.50` 为 `33/56 + 43/79`、bg_FP `8/512`），明显超越线上 `e78 @0.20`（`26/56 + 34/79`、bg_FP `7/512`）与官方 `11n @0.25`（`25/56 + 34/79`、bg_FP `10/512`）；误报主要为黑色方形智能手表与手握水瓶。
  - **车内域捷径塌陷**：`mdad_test`（192 可见正样本）`v0 @0.25` 仅 **`2/98 + 3/94`**（bg_FP `0/200`，远低于官方 `11n` 的 `16/98 + 25/94` 与 `e78` 的 `85/98 + 83/94`）；`statefarm_eval`（188 正样本）仅 **`13/96 + 0/92`**（bg_FP `0/264`）。
- **根因与数据红线**：`phone_det_v0` 训练集中 3MDAD（1,398 张）与 State Farm（528 张）100% 为纯背景，正样本 100% 来自 COCO，导致网络学到“车内固定机位画风 => P(phone) ≈ 0”的域-标签捷径。3MDAD `val` 113 张正样本逐轮复测证实：第 1 轮（`epoch0`）`@0.10` 尚有 `60/113`（高于官方 `11n` `35/113`），到 `epoch10`/`epoch20` 暴跌至 `2/113`，侧面始终 `0/54`。
- **线上配置**：`config/current.yaml` **未改动**，仍保持第 3 轮 `e78`（`b9a3dad9…`，`@0.20`）。后续 Phase 2 禁止混入无正样本配对的独立域背景，车内紧框预填亦不可用 `v0`（需改用 `COCO yolo11s`）。

### 21.2 Phase 2 车内手机紧框审核包（2026-11-27，待人工审核）

- **生成脚本与审核目录**：新增 `yolo_phone/core/labels.py` 的 `phone_json_to_yolo(path)` 与 `yolo_phone/prepare_phone_tight_review.py`，生成 `yolo_phone/data/phone_tight_review_20261127/`（已在 `config/datasets.yaml` 登记为 `phone_tight_review_v1`，`manifest_sha256` `53b4de01…`；**无 `data.yaml`**，待人工审核后才可导出）。新增 3 项单测于 `tests/test_multiview_dataset.py`。
- **样本构成（共 527 张，来自 `train_targeted_round4` 已确认有框正样本）**：
  - `train_3mdad_front_01`：**140 张**（3MDAD 正面 `AC5..AC8`，覆盖 35 位训练司机，`COCO yolo11s` `conf>=0.12` 全图 + ROI 预填命中 **118 张**）；
  - `train_3mdad_side_01`：**134 张**（3MDAD 侧面 `AC5..AC8`，覆盖 35 位训练司机，预填命中 **65 张**）；
  - `train_statefarm_01`：**182 张**（State Farm `c1..c4`，覆盖 23 位训练司机，预填命中 **127 张**）；
  - `val_3mdad_01`：**71 张**（3MDAD 独立 5 位 `val` 司机 `front/side` `AC5..AC8`，**严格不读模型分数、全空 `shapes: []`**）。
- **硬性约束与防泄漏**：预填强制使用 `COCO yolo11s`（SHA-256 `85a76fe8…`，仅 COCO 类 67 `cell phone`），禁止使用受域抑制的 `phone_v0`；不读取 3MDAD `test` 与 State Farm `eval`（`p016/p021/p026`），与 3MDAD `test` 440 张、State Farm `eval` 452 张及外部基准 647 张 SHA-256 重合为 `0`。审核规则：标签统一为 `phone`，四边紧贴可见手机本体（不含手掌/人脸）；完全遮挡不可见则删空全部框，导出时整张排除、绝不作背景。

### 21.3 Phase 2 `phone_det_v1` 导出与 RTX 5080 训练包（2026-11-27 完成）

- **审核完成与回执**：用户确认“审核完了”，核验 527 个 JSON 零格式错误（`phone_json_to_yolo` / `validate_phone_label` 全部通过），保留紧框正样本 `train 420`（3MDAD 正面 131 / 侧面 114、State Farm 175）与 `val 66`（3MDAD 独立 5 位 val 司机：正面 32 / 侧面 34），不可见删空排除 `36 + 5 = 41` 张（绝不作背景）。审核回执写入 `human_review_receipt.json`，[datasets.yaml](yolo_phone/config/datasets.yaml) 已将 `phone_tight_review_v1` 置为 `historical`。
- **扩充 COCO 困难负样本**：扩展 `builders/fetch_coco_phone.py`（新增 `--clock-neg` / `--car-neg` / `--selection-name`，保持原 `selection.json` 不变），增量拉取生成 `selection_v1.json`：`train2017` 正样本 4,253 + 困难负样本 **6,000**（`3,000 person+primary` + `1,500 person+clock` + `1,500 person+car`，严格排除任何 `cell phone` 图），`val2017` 189 + 200（总计 10,642 张，0 失败）。
- **均衡导出 `phone_det_v1_20261127`**：新增 `yolo_phone/export_phone_v1.py` 导出并登记为 `phone_det_v1`（`manifest_sha256` `611d7dad…`，`tests/test_multiview_dataset.py` 新增 2 项单测）：
  - `train` **11,523 张**（正样本占比 40.6%）：COCO 4,253 正 / 6,000 负 + 3MDAD 245 紧框正（246 框）/ 500 均衡背景（正面 250 / 侧面 250，优先 AC12/14/15/16）+ State Farm 175 紧框正（188 框）/ 350 均衡背景；
  - `val` **554 张**（正样本占比 46.0%）：COCO 189 正 / 200 负 + 3MDAD val 66 紧框正 / 99 背景；
  - 司机、`statefarm_base_1of8` 快照及 SHA-256 防泄漏核验（含 3MDAD test 440、State Farm eval 452、外部基准 647）全通过（重合 `0`）。
- **训练计划与 Windows 训练包**：新建规范计划 `yolo_phone/experiments/phone_det_v1_20261127/plan.yaml`（起点仍为**官方 `yolo11n.pt`** `0ebbc80d…`，禁止从 `phone_v0` 续训），构建自包含包 `transfer/yuAn-windows-phone-v1/` 与 `transfer/yuAn-windows-phone-v1.zip`（12,077 张实体图片与标签校验 0 不符，`verify_windows.py --allow-cpu` 与两套 `--dry-run` 一致）。线上 `config/current.yaml` 保持 `e78` 未改动。

### 21.4 Phase 2 `phone_det_v1` 归档、三基准验收与 `local_demo` 双模式上线（2026-11-27 完成）

- **训练归档**：Windows / RTX 5080 跑完 80 轮（`batch 32`、耗时 `2245.54 s` ≈ 37.4 分钟），产物移入 `yolo_phone/runs/phone_det_v1_20261127_yolo11n/`，实验档案在 `yolo_phone/experiments/phone_det_v1_20261127/`（`resolved_plan.json`、`result.json`、`status.json`、`val_eval.json`、`README.md`）。`best.pt` 为第 **74 轮**（SHA-256 `2a5f63b36535a7ea…`，Ultralytics 矩形 `val` `mAP50 0.65009 / mAP50-95 0.40831`；本地 MPS 复验 `0.65093 / 0.40967`），`last.pt` 为第 80 轮（`a31065e87e1b0093…`）。中间检查点 `epoch0`–`epoch70.pt` 移入废纸篓 `~/.Trash/taishan-cleanup-2026-11-27-phone-v1/`；[datasets.yaml](yolo_phone/config/datasets.yaml) 将 `phone_det_v0` 置为 `historical`。
- **同口径 `val`（554 张）与阈值选定（`eval_val.py`）**：方形 640 `predict` 下，`phone_v1 e74` 全集 `mAP50 0.5798 / mAP50-95 0.3812`、`maxF1 0.6058`；COCO 子集小目标召回 `38/76`、困难负样本 FP 由 `v0` 的 `30/200` 降至 `23/200`；**3MDAD 车内子集 `mAP50` 从 `v0` 的 `0.1193` 跃升至 `0.6146`**（`@0.25` 正样本 `5/66 → 43/66`，侧面 `0/34 → 23/34`），证实车内域-标签捷径已消除。严格依据 `val` 在 `0.20..0.60` 选定默认阈值 **`0.40`**（`score=140`，`155/255` 命中、`15/299` 误报，其中 3MDAD 背景仅 `2/99`）。
- **三基准一次性验收（`experiments/prototype_scenario_c_20261119/results_phone_v1/report.json`，锁死 `--eval-conf 0.40`）**：
  - `external_non_sf`（647 张）：`phone_v1 @0.40` 命中 `43/56 texting + 57/79 calling = 100/135`（`bg_FP 15/512`，`rule_acc 99.0%`；其中 `smartphone_photo` `76/97`、`bg_FP 5/367`），显著超越 `e78 @0.20`（`60/135`）与 `phone_v0 @0.423`（`84/135`、`17/512`）；
  - `mdad_test`（440 张）：从 `v0` 的 `5/192` 恢复至 `63/98 + 68/94 = 131/192`（原手机检出 `82 + 68 = 150/192`、`bg_FP 3/200` 低于 `e78` 的 `6/200`、`not_vis 2/48` 低于 `11/48`；剩余主要短板为双手高举打字时先验规则将 19 例 `texting` 判为 `calling`）；
  - `statefarm_eval`（452 张）：从 `v0` 的 `13/188` 恢复至 `88/96 + 49/92 = 137/188`（`bg_FP 2/264`，开 `require_wrist` 降为 `1/264`；`e78 @0.20` 为 `188/188`）。
- **模块化与 `local_demo` 双模式上线**：抽取 `yolo_phone/core/scenario_c.py`（补齐 `tests/test_scenario_c.py`）；`config/current.yaml` 保留 `e78` 顶层基线不变，新增 `default_engine: scenario_c` 与 `scenario_c` 配置块（`phone_v1` `e74` `@0.40` + 按需触发 `yolo11n-pose.pt` `869e83fc…`）。`local_demo/server.py` 与 `index.html` 支持 `场景 C · phone_v1`（默认）与 `端到端 · e78` 实时切换及“手持校验（防支架）”“姿态辅助线”开关，全部 47 项单测与本机 HTTP 冒烟验证通过，服务保持运行于 `http://127.0.0.1:8765`。
- **方案 A 几何规则收紧（2026-11-27，基于 `val` 与实时画面反馈）**：针对近景前置摄像头举屏看手机及车内高举打字误判 `calling` 问题，收紧 `yolo_phone/core/scenario_c.py`（`head_box` 去虚胖外扩、改用手机中心/上部四分位点与头部距离判定 `calling`、增加近景大框透视否决 `oversized_close_to_camera`，并加入正脸眼鼻遮挡与脸部中线否决 `blocking_front_face`，仅在正脸双眼/双耳同时可见且非紧贴耳朵时生效，不伤及侧脸打电话）；`tests/test_scenario_c.py` 扩展至 8 项（全部 51 项单测通过）。`3MDAD val` 规则准确率由 `82.1%`（`29/40 texting, 26/27 calling`）→ `92.5%` → 进一步提升至 **`95.5%`**（`39/40 texting, 25/27 calling`），实测截图（`oversized_close_to_camera`）与正脸高举看手机（`md_RGB2_SUB48ACT5F23`，`blocking_front_face`）均纠正为 `texting`；`local_demo` 已重启上线（`PID 40627`），三基准留出集待实测确认后再决定是否重跑回归。

## 22. 2026-11-28 仓库整理与场景 C 提交归档

用户全选四项工作区整理并选择本地分模块提交（暂不 push），清理记录见 `yolo_phone/archive/cleanup-2026-11-28.json`：
- **Git 模块化归档**：将场景 C 全部积压改动拆分为规范提交——单类手机检测数据集/构建脚本/Phase 1–2 训练归档（`cf4e2054`）、场景 C 几何规则/原型评估/`local_demo` 双模式上线（`af0fcdeb`）、脚本归整至 `builders/`（`ea8f9b23`）以及文档与清理记录同步。
- **一次性脚本归整**：将已执行完毕的 5 个轮次/阶段脚本（`prepare_targeted_round.py`、`prepare_targeted_round3.py`、`prepare_targeted_round4.py`、`prepare_phone_tight_review.py`、`export_phone_v1.py`）统一移入 `yolo_phone/builders/`，同步修正 `BASE`/`sys.path`、内部导入与 `tests/test_multiview_dataset.py`；`yolo_phone/` 顶层仅保留 5 个日常通用入口（`train.py`、`evaluate_reviewed_holdout.py`、`check_validation.py`、`export_targeted_round.py`、`relink_sources.py`）。
- **大体积临时产物清理（释放约 5,004 MiB，均移入 `~/.Trash/taishan-cleanup-2026-11-28-83f8ff3f` 可恢复）**：清理 `transfer/` 历史打包压缩包与图片/权重副本（保留 `transfer/yuAn-windows-phone-v1/` 下 8 个轻量脚本模板）、仓库根空 `runs/`（并在 `.gitignore` 追加 `/runs/`）、`outputs/~$检查报告_驭安_已填写.docx`、`.alma-snapshots/`（582 MiB）以及全部 `.DS_Store` / `__pycache__`。
- **文档与配置备注同步**：更新 `yolo_phone/README.md`、`yolo_phone/local_demo/README.md`、`yolo_phone/builders/README.md`、`yolo_phone/SCENARIO_C_PLAN.md`、`yolo_phone/archive/README.md`，修正 `config/current.yaml` 过时注释及 `config/datasets.yaml` 第 4 轮状态/备注（未改任何 `path`、`manifest_sha256` 或模型参数）。
- **核验**：全部 51 项单测通过，10 个 CLI 脚本 `--help` 通过，项目内软链接 0 失效，运行中的 `local_demo` 服务未受影响。

## 23. 2026-11-28 ～ 2026-11-29 泰山派 RK3566 开发板信息与场景 C 端侧部署

已完成**场景 C（`phone_v1` INT8 + 按需 `yolo11n-pose` 混合量化 + 几何规则 + 时序防抖 + 姿态跳帧缓存）**在泰山派实体 NPU 上的部署与实测验收：

1. **开发板硬件、系统与连接信息**：
   - **设备与算力资源**：主机名 `lckfb-taishanpi`（立创泰山派 RK3566，`aarch64`，内存 `1.9 GiB` + Swap `983 MiB`，15 GiB eMMC 可用约 `7.7 GiB`）。
   - **系统与内核**：`Armbian_community 26.11.0-trunk.120 resolute`（`ID=ubuntu`，系统默认 Python `3.14.4`），内核 `Linux 6.1.172-vendor-rk35xx`。
   - **NPU 驱动与设备节点**：`RKNPU driver v0.9.8`，6.1 内核走 DRM 节点 `/dev/dri/renderD128`（非旧版 `/dev/rknpu`），NPU 最高主频 `900 MHz`（`rknpu_ondemand`）；用户 `arc928` 已在 `render` / `video` / `sudo` 组。
   - **网口连接与 SSH**：经 Mac USB 网卡（`en7`）互联网共享 `bridge100`（`192.168.2.1`）直连 DHCP 分配 IP **`192.168.2.3`**，SSH 用户名 `arc928`，登录 / `sudo` 密码 **`0`**；2026-11-29 已将 Mac 公钥 `~/.ssh/id_ed25519.pub` 写入板端 `/home/arc928/.ssh/authorized_keys`，支持免密 SSH（`ssh arc928@192.168.2.3`）。注：板端经互联网共享直连 PyPI 拉取大包容易卡顿，后续扩展依赖 wheel 建议由 Mac 预下载后 `scp` 离线安装。
2. **板端运行时与仓库工具链**：
   - **NPU 运行时库**：`/usr/lib/librknnrt.so`（官方 `aarch64` `v2.3.2`，`429f97ae6b@2025-04-09T09:09:27`）。
   - **板端运行环境**：部署目录 `~/taishanpi_board_app/`，通过 `uv` 创建独立 Python `3.12.16` 虚拟环境 `~/taishanpi_board_app/.venv_board`（避开系统 Python `3.14.4` 与 `rknn-toolkit-lite2` 不兼容），离线安装 `rknn-toolkit-lite2==2.3.2`、`numpy==1.26.4`、`opencv-python-headless==4.11.0.86`、`setuptools==81.0.0`。
   - **仓库工具链**：新增 `yolo_phone/deploy_rknn/`（`export_rknn_onnx.py`、`rknn_postprocess.py`、`temporal.py`、`convert_rknn.py`、`convert_pose_hybrid.py`、`prepare_convert_bundle.py`、`prepare_pose_hybrid_bundle.py`、`prepare_board_bundle.py` 及 `board/`）；[core/scenario_c.py](yolo_phone/core/scenario_c.py) 抽出零 PyTorch 依赖的 `extract_primary_person_from_arrays()`；新增 [tests/test_deploy_rknn.py](yolo_phone/tests/test_deploy_rknn.py) 后全仓 **58 项单测** 通过。
3. **当前已部署模型（`~/taishanpi_board_app/models/`）与实机 RK3566 NPU 验收**：
   - **ONNX 与转换**：在 Linux `x86_64`（Grok Bot + `rknn-toolkit2==2.3.2`）完成编译；导出静态 `640×640` 拆分多尺度检测/姿态头单文件 ONNX（`opset=12`，本机 `onnxruntime` 与 `.pt` 最大误差 `phone_box <= 6e-05 px`、`kpt <= 0.00037 px`），量化校准集严格来自 `phone_det_v1` `train`（`calib_phone 160`、`calib_pose 120`，与 3MDAD `test` 440 及 State Farm `eval` 452 SHA-256 `0` 重合）。
   - **常驻主模型**：`phone_v1_rk3566_i8.rknn`（INT8，`4.13 MiB`，SHA-256 `44451b6a5129c23aa560015dcdff42cd0646a081ee4d1bdd70e054f744d38272`）。
   - **默认按需姿态模型**：`yolo11n_pose_rk3566_hybrid.rknn`（`cv4_head` 混合量化：15 层 `cv4` 关键点分支 FP16、主干与特征融合 INT8，`4.97 MiB`，SHA-256 `4879c9768044978b9536d298b5d14de8ffa53c5edf68a084c19753af8addcd51`）；同时保留全 FP16 备份 `yolo11n_pose_rk3566_fp16.rknn`（`7.62 MiB`，SHA-256 `d535611b10bcb01a4757bc992570d5398fbda6001b28b8ec9c1d06ae6d21dc87`）。
   - **20 张 `val_smoke` 实体 NPU 精度**：`phone_v1` INT8 命中 `10/10`（`mean_iou 0.9732`、`bg_fp 0/5`）；`hybrid_cv4_head` 头/腕关键点 L2 中位误差 `1.51 px`（均值 `3.15 px`）、配参考手机框规则一致 `20/20`、端到端一致 `19/20`（唯一差异 `md_RGB2_SUB3ACT8F139` 为 `AC8` 正样本在实机 INT8 上被正确检出并判为 `calling`）。
   - **30 帧实体 NPU 稳态延迟**（默认 `--pose-interval 3` 姿态跳帧缓存，无手机或切换分辨率时自动清缓存，图片目录模式自动关闭缓存）：
     - 无手机帧（`IDLE`）：`58.6 ms`（**`17.1 FPS`**，`phone 56.4 ms`）；
     - 持机帧（`pose_interval=1`）：`136.1 ms`（`7.3 FPS`，`pose 73.0 ms`；对比全 FP16 姿态 `160.1 ms` / `4.6 FPS`）；
     - 持机帧（`pose_interval=3`，默认）：`84.8 ms`（**`11.8 FPS`**，`pose_avg 23.8 ms`，30 帧实际触发姿态 10 次、复用 20 次）；整机占用内存约 `528 MiB`，压测 `soc-thermal 36°C`。
4. **摄像头接入与板端常用启动命令**（2026-11-29 已接入奥比中光 `Astra Pro Plus`：RGB 端 `2bc5:0501` 走 Linux 6.1 内核原生 `uvcvideo` 免驱挂载至 `/dev/video0`，支持 `YUYV 640×480@30fps` 与 `MJPG 1280×720@30fps`，无需安装 OrbbecSDK / ROS 2；深度端 `2bc5:0403` 本项目不使用；`/dev/video1` 为元数据节点）：
   ```bash
   ~/taishanpi_board_app/.venv_board/bin/python ~/taishanpi_board_app/run_board.py --source /dev/video0 --width 640 --height 480 --fps 30 --web-port 8080 --show-pose
   ```
   实测接入 `/dev/video0` 后网页预览 `http://192.168.2.3:8080`、`/health`、`/status`、`/stream.mjpg` 均正常，空载约 `17.9–18.5 FPS`（单帧 `total_ms` 约 `53.9–55.4 ms`，触发 pose 帧约 `122.8–130.5 ms`）。

## 24. 2026-11-29 仓库整理与泰山派 RK3566 部署代码归档

用户确认全部 4 项仓库整理，按模块本地提交（暂不 push），清理清单见 [cleanup-2026-11-29.json](yolo_phone/archive/cleanup-2026-11-29.json)：
- **导入路径与部署说明完善**：修复 [convert_rknn.py](yolo_phone/deploy_rknn/convert_rknn.py) 与 [convert_pose_hybrid.py](yolo_phone/deploy_rknn/convert_pose_hybrid.py) 在仓库根目录直接运行的 `core` 模块导入兜底，同步更新 [deploy_rknn/README.md](yolo_phone/deploy_rknn/README.md)、[BOARD_README.md](yolo_phone/deploy_rknn/board/BOARD_README.md) 与 [prepare_board_bundle.py](yolo_phone/deploy_rknn/prepare_board_bundle.py)（对齐 `cv4_head` 混合量化、`--pose-interval 3`、6.1 内核 `/dev/dri/renderD128` 与 Astra Pro Plus `/dev/video0`）。
- **大体积临时产物清理（释放约 184.42 MiB，移入 `/Users/arc928/.Trash/taishan-cleanup-2026-11-29-b8e07e02` 可恢复）**：清理 `transfer/` 下 RKNN 打包物（`rknn_convert_bundle`、`rknn_pose_hybrid_bundle`、`taishanpi_board_app` 及对应 `.zip`，保留 `transfer/yuAn-windows-phone-v1/` 8 个脚本模板）、`evals/statefarm_eval_targeted_round{3,4}_*/predictions/`（保留 `raw_predictions.json`、`summary.json`、`report.csv` 与 `val_files_sha256.json`）以及全部 `.DS_Store` / `__pycache__`。
- **文档与版本归档**：同步更新 [yolo_phone/README.md](yolo_phone/README.md)、[SCENARIO_C_PLAN.md](yolo_phone/SCENARIO_C_PLAN.md)、[archive/README.md](yolo_phone/archive/README.md) 与本节记录（按用户确认保留第 23 节板端运维信息原样）；本地分模块提交 `deploy_rknn` 功能与本次文档整理记录。
- **核验**：全部 58 项单测通过、`deploy_rknn` 7 个 CLI 脚本 `--help` 通过、`yolo_phone/` 软链接 0 失效，清理后无残留 `.DS_Store` / `__pycache__`，运行中的 `local_demo` 服务（PID `40627`）未受影响。

## 25. 2026-11-30 泰山派板端并发流水线与 C 零拷贝推理加速

已完成泰山派板端运行时两层性能优化（均为可独立回退的增量升级，`core/scenario_c.py` 几何规则与网页逻辑保持不变）：

1. **第一层：Python 三线程异步流水线 + 预分配预处理 + 精细打点**：
   - [rknn_postprocess.py](yolo_phone/deploy_rknn/rknn_postprocess.py)：新增 `LetterboxPreprocessor` 复用预分配连续缓冲并原位写入 RGB（泰山派 Cortex-A55 上 `640×480` 预处理耗时由 `5.83 ms` 降至 `0.63 ms`，最高 `9.3×` 提速），同时通过 `scores_grid.max() < conf_thr` 短路空闲尺度、并将 `nms_xyxy()` 改用 `argsort(kind='stable')` 保持同分网格降序确定性。
   - [engine.py](yolo_phone/deploy_rknn/board/engine.py)：`ScenarioCBoardEngine` 接入 `LetterboxPreprocessor`，新增手机中心位移突变提前刷新姿态缓存（`pose_refresh_dist_ratio=0.75`）及逐阶段 `timing_ms`（`prep_ms`、`phone_ms`、`phone_post_ms`、`pose_ms`、`pose_post_ms`、`logic_ms`、`post_ms`、`total_ms`）。
   - [run_board.py](yolo_phone/deploy_rknn/board/run_board.py)：拆分为 `LatestFrameGrabber`（最新帧采集 + 断流自动重连）、NPU 推理主循环与 `AsyncMjpegEncoder`（无人打开 `/stream.mjpg` 时跳过 `draw_overlay` + JPEG 编码，省掉 Cortex-A55 `7.31 ms/帧`，有人看时异步限帧编码），新增 `--cv-threads 2`、`--web-fps 15`、`--fourcc`、`--pose-refresh-dist`、`--no-async` 与板载温频/RSS 遥测；配套新增 [tune_npu.sh](yolo_phone/deploy_rknn/board/tune_npu.sh) 与 [benchmark_board.py](yolo_phone/deploy_rknn/board/benchmark_board.py)。
2. **第二层：C 零拷贝 DMA 与原生 INT8/FP16 解码后端（`librknn_zc.so`）**：
   - 新增 [csrc/rknn_api.h](yolo_phone/deploy_rknn/board/csrc/rknn_api.h)（官方 `v2.3.2`）、[csrc/rknn_zc.h](yolo_phone/deploy_rknn/board/csrc/rknn_zc.h)、[csrc/rknn_zc.c](yolo_phone/deploy_rknn/board/csrc/rknn_zc.c)、[build_rknn_zc.sh](yolo_phone/deploy_rknn/board/build_rknn_zc.sh) 与 [rknn_zc.py](yolo_phone/deploy_rknn/board/rknn_zc.py)，同步纳入 [prepare_board_bundle.py](yolo_phone/deploy_rknn/prepare_board_bundle.py)（共 16 个打包条目）。
   - 使用 `rknn_create_mem` + `rknn_set_io_mem` 绑定输入/输出 NPU DMA 内存，`LetterboxPreprocessor` 通过 `external_rknn_buf` 直接将 RGB 写入 `phone` 输入 DMA；直接在输出 DMA 上按 `zp/scale` 过滤 `cls_0..2`，仅对命中网格做 DFL 解码，且 `pose` 仅对 NMS 保留人体解码 17×3 关键点（兼容 `INT8`/`FP16`/`FP32`）。板端 `gcc 15.2.0` 零警告编出 `~/taishanpi_board_app/librknn_zc.so`（`71K`），`--backend auto` 自动选用 `rknn_zc`（未编译时回退 `rknn`）。
3. **泰山派 RK3566 实体 NPU 等价性与 A/B 实测验收**：
   - `val_smoke` 20 张实测：`rknn_zc` 与 `RKNNLite` 标签 **`20/20` 一致**（`max_box_diff=0.0015 px`、`max_conf_diff=0.000207`、`max_kpt_diff=0.00 px`，相对 FP32 参考 `19/20`）；全 FP16 姿态模型冒烟 `3/3` 一致。
   - 同机同参数 A/B 基准（`iters=30`，`cv_threads=2`）：空载 `58.63 ms (17.00 FPS)` → **`46.64 ms (21.41 FPS)`**（`+25.9%`，`p95 63.29 → 46.82 ms`）；持机 `pose_interval=1` `134.31 ms (7.42 FPS)` → **`104.43 ms (9.56 FPS)`**（`+28.8%`）；持机 `pose_interval=3` `84.08 ms (11.86 FPS)` → **`66.15 ms (15.09 FPS)`**（`+27.2%`）；进程 `VmRSS` 由 `103.5 MiB` 降至 **`83.7 MiB`**（节省 `19.8 MiB` / `-19.2%`）。
   - 单元测试新增 6 项后全仓 **`64` 项单测通过**，`prepare_board_bundle.py` 临时打包及独立运行验证通过。

## 26. 2026-11-30 Phase 4A 疲劳驾驶与转头聊天监测分支（本机开发与验收完成）

按用户选定路线完成网约车 DMS **Phase 4A（疲劳驾驶 + 转头与乘客聊天）**，在保持原有 `phone_v1` + 按需 `yolo11n-pose`、C 零拷贝 `librknn_zc.so` 与 `TemporalAlertTracker` 完全向后兼容的前提下接入轻量人脸分支（规划文档见 [PHASE4_DMS_PLAN.md](yolo_phone/PHASE4_DMS_PLAN.md)）：

1. **人脸模型实证核验与配置登记**：
   - 下载并校验 `yolo_phone/models/face/RetinaFace_mobile320.onnx`（1,715,779 bytes，SHA-256 `1061ac88e7c833cf058c3e8eb50367dc5e3daadcc14967b5dede8ac4409b86fa`）与 `yolo_phone/models/face/2d106det.onnx`（5,030,888 bytes，SHA-256 `f001b856447c413801ef5c42091ed0cd516fcd21f2d6b79635b1e733a7109dbf`），登记于 [config/current.yaml](yolo_phone/config/current.yaml) 可选 `face_dms` 段（默认 `face_conf: 0.50`、`face_interval: 2`）与 [core/config.py](yolo_phone/core/config.py)。
   - 实图核验结果：`RetinaFace_mobile320.onnx` 输出已过 softmax（`[3.06e-5, 0.99997]`），`BGR - [104, 117, 123]` 优于 RGB（`3MDAD val front` `103/110` vs `97/110`）；`2d106det.onnx` 动态 batch `['None', 3, 192, 192]` 且图内自带 `Sub(127.5) / Mul(0.0078125)`（RGB `[0..255]` 输入）；人工读图锁定 106 点索引（左眼 `35,41,42,39,37,36`、右眼 `89,95,96,93,91,90`、嘴角 `52,61`、内唇三对 `(66,54),(62,60),(70,57)`、PnP `86,0,35,93,52,61`），并修复 `solvePnP` 负 Z 镜像根（正 Z 初始猜测后 `pose_ok` 由 `93.1% → 99.02%`，`pitch < 0` 为低头、`yaw < 0` 为朝向画面左侧）。
2. **零 PyTorch 核心算法、状态机与双端集成**：
   - 新增 [deploy_rknn/face_postprocess.py](yolo_phone/deploy_rknn/face_postprocess.py) 与 [core/face_metrics.py](yolo_phone/core/face_metrics.py)（EAR、MAR、`solvePnP`、3 秒个人中性基线自适应校准 `DriverBaselineCalibrator`，支持斜向仪表台相机 `|yaw| <= 60°`）。
   - 升级 [deploy_rknn/temporal.py](yolo_phone/deploy_rknn/temporal.py)：保留 `TemporalAlertTracker` 不变，新增 `DmsTemporalTracker`（按秒计时：闭眼微睡眠 `>=1.5s`、30s `PERCLOS >= 28%`、持续哈欠 `>=1.2s`/60s 计数、未看手机低头 `>=2.0s`、转头 `>=2.5s` 过滤看后视镜并结合嘴部波动区分 `talking_passenger`/`looking_away`，含大偏航 `|ΔYaw|>25°` 远眼透视保护与 8 类优先级仲裁）。
   - 扩展 [deploy_rknn/board/engine.py](yolo_phone/deploy_rknn/board/engine.py)、[deploy_rknn/board/run_board.py](yolo_phone/deploy_rknn/board/run_board.py)（`phone+pose` 继续走 `librknn_zc.so`，可选人脸模型支持 `.rknn`/`.onnx` 自动识别、间隔跟踪缓存与网页实时面板）及 [deploy_rknn/prepare_board_bundle.py](yolo_phone/deploy_rknn/prepare_board_bundle.py)（产出 `transfer/taishanpi_board_app.zip`）。
   - 扩展 [local_demo/server.py](yolo_phone/local_demo/server.py) 与 [local_demo/index.html](yolo_phone/local_demo/index.html)（新增 `疲劳与转头监测` 开关、`重新校准基线` 按钮、`/api/dms/recalibrate`、`/api/dms/reset` 与实时 EAR/MAR/Yaw/Pitch 看板）。
   - 新增 Grok Bot RKNN 转换脚本 [deploy_rknn/convert_face_rknn.py](yolo_phone/deploy_rknn/convert_face_rknn.py) 与 [deploy_rknn/prepare_face_convert_bundle.py](yolo_phone/deploy_rknn/prepare_face_convert_bundle.py)，导出静态 `[1,3,192,192]` `2d106det_static.onnx`（与原动态模型最大误差 `0.00e+00`）并打包至 `transfer/rknn_face_convert_bundle.zip`（`10.62 MB`，与 `3MDAD test (440)` / `State Farm eval (452)` SHA-256 重合均为 `0`）。
3. **离线评估、单测与冒烟验收**：
   - [eval_offline.py](yolo_phone/experiments/phase4a_face_dms_20261130/eval_offline.py) 离线报告（见同目录 `report.json` / `README.md`）：`3MDAD val front`（110 张）检出 `102/110 (92.7%)`、`pose_ok 99.02%`、Mac CPU `6.09 + 3.30 ms`；去重外部 `Multi-Class`（200 张）检出 `185/200 (92.5%)`、`pose_ok 98.92%`。
   - 新增 [tests/test_face_dms.py](yolo_phone/tests/test_face_dms.py) 后全仓 **`72` 项单测全部通过**；`transfer/taishanpi_board_app/` 独立 ONNX 冒烟（3 张 `val_smoke_face`）与 `local_demo/server.py`（临时 8766 端口验证 `/health`、`/api/predict`、`/api/dms/recalibrate`、`/api/dms/reset` 后恢复原 PID `40627` `runtime.json`）均通过。
   - **2026-12-02 泰山派 RK3566 实体 NPU 部署与联调验收完成**：
     - 归档并校验 4 份转换产物（保存于 gitignored `yolo_phone/models/face/` 与板端 `~/taishanpi_board_app/models/`，报告归档于 `yolo_phone/experiments/phase4a_face_dms_20261130/rknn_conversion_report.json` 与 `rk3566_npu_eval.json`）：
       - 默认推荐：`retinaface_mobile320_rk3566_i8.rknn`（`643,875 B`，SHA-256 `a5267158…`）+ `landmark_2d106_rk3566_fp16.rknn`（`2,590,060 B`，SHA-256 `41b4d364…`）；
       - 同目录保留备选：`retinaface_mobile320_rk3566_fp16.rknn`（`1,053,500 B`，`081dfed5…`）与 `landmark_2d106_rk3566_i8.rknn`（`1,381,830 B`，`988f2030…`）。
     - **20 张 `val_smoke_face` 实体 NPU 精度**：默认 `rf_i8 + lmk_fp16` 命中 `19/20`（唯一漏检为极端回身低头图 `Yaw -52.7°/Pitch -35.5°`，FP32 置信度仅 `0.577`）、`mean_iou 0.9275`、同框 L2 中位 **`0.037 px`**、端到端 L2 `0.532 px`、`EAR_MAE 0.0091`、`MAR_MAE 0.0091`、`Yaw/Pitch MAE 1.37°/1.26°`；备选 `rf_fp16 + lmk_fp16` 命中 `20/20`（`mean_iou 0.9945`、`EAR_MAE 0.0022`、`Yaw_MAE 0.23°`）。
     - **完整引擎实体 NPU 帧率**（`phone + pose` 走 C 零拷贝 `rknn_zc`，人脸分支走 `RKNNLite`，`cv_threads=2`，30 帧稳态）：默认 `rf_i8 + lmk_fp16` 巡航（`face_interval=2`）**`14.21 FPS`**（`69.90 ms`：`phone 46.07 + face_det 8.14 + face_lmk 14.21`）、`face_interval=1` `12.79 FPS`、持机（`pose_interval=3, face_interval=2`）**`11.11 FPS`**（`89.41 ms`）、`RSS 139.8 MiB`、`soc-thermal 37.8°C`（备选 `rf_fp16 + lmk_fp16` 巡航 `13.10 FPS`，`rf_i8 + lmk_i8` 巡航 `15.32 FPS`）。
     - 同步升级 `board_service.sh` 展示人脸 DMS 配置与指标并经 `board_ctl.sh` 启动实机服务：`/dev/video0`（Astra Pro Plus）+ `http://192.168.2.3:8080` 网页、`/health`、`/status`、`/stream.mjpg` 与 3 秒基线校准（`cal=OK`）均验证正常，实况 `12.5–13.5 FPS`、`RSS ~125–128 MiB`。

## 27. 2026-12-09 Phase 4A 仓库整理与分模块提交归档

用户确认近期收尾方案并选择仅本地分模块提交（暂不 push），清理清单见 [cleanup-2026-12-09.json](yolo_phone/archive/cleanup-2026-12-09.json)：
- **临时打包与系统残留清理（释放约 `22.81 MiB`，移入 `/Users/arc928/.Trash/taishan-cleanup-2026-12-09-a580d010` 可恢复）**：清理 `transfer/` 下 Phase 4A 临时产物（`rknn_face_convert_bundle` 及 `.zip`、`taishanpi_board_app` 及 `.zip`，保留 `transfer/yuAn-windows-phone-v1/` 8 个训练模板脚本）以及全仓 4 个 `.DS_Store` 和 6 个 `__pycache__/`；`yolo_phone/models/face/` 下 2 个 ONNX 与 4 个 RKNN 模型、数据集、`runs/*/weights/` 及评估记录均完整保留。
- **文档补齐与分模块本地归档**：补齐 [local_demo/README.md](yolo_phone/local_demo/README.md) 的 Phase 4A 疲劳与转头监测及接口说明，同步更新 [models/face/README.md](yolo_phone/models/face/README.md)、[yolo_phone/README.md](yolo_phone/README.md)、[archive/README.md](yolo_phone/archive/README.md) 与本节记录；将 Phase 4A 核心与 RK3566 部署代码、`local_demo` 集成、离线与 NPU 验收报告及本次清理文档按模块完成本地提交。
- **核验**：全部 **72 项单测**通过、10 个主要 CLI 脚本 `--help` 通过、`yolo_phone/` 全部 `96,959` 条软链接 `0` 失效、清理后无残留 `.DS_Store` / `__pycache__`，运行中的 `local_demo` 服务（PID `40627`）保持原状未受影响。
