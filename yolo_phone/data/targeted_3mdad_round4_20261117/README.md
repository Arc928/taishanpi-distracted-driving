# 3MDAD 针对性补充候选 第 4 轮（2026-11-17，可见正样本回补）

目的：平衡第 2–3 轮累计新增 700 张困难背景后正样本偏少（尤其是 `calling` 及低/中置信度区间掉坡）的问题，从 3MDAD `train` 司机补充高可见度正样本并优先覆盖 `e78` 置信度偏低（`0.20–0.70`）的边界可见帧。

由 `prepare_targeted_round4.py` 生成，挖掘模型为当前线上权重 `e78`（SHA-256 `b9a3dad9…`），预填阈值 `0.20`（`config/current.yaml`）。
- 只读 35 位 3MDAD **train** 司机；`val`、`test` 未读取（`val` 保持 212 张不变，方便与第 2/3 轮直接对照）。
- 已选帧（5003 张）全部排除；与现有 `train/val`、3MDAD `test` 的司机和 SHA-256 隔离检查均通过。
- **全部待人工审核，没有任何自动接受的标签；空 JSON 不等于背景。**

## 批次

在 X-AnyLabeling 打开 `review/train/<批次>/`：

| 批次 | 张数 | 覆盖组合与配额 | 置信度分层（`e78`） | 预填 |
|---|---:|---|---|---|
| `pos_texting_01` | 245 | `front/AC5` 70、`side/AC5` 70、`side/AC6` 70、`front/AC6` 35 | borderline(`0.20–0.70`) 120 / high_conf(`≥0.70`) 125 | 全 245 张均有 `conf≥0.20` 预填框 |
| `pos_calling_01` | 279 | `front/AC7` 70、`front/AC8` 70、`side/AC7` 70、`side/AC8` 69 | borderline(`0.20–0.70`) 117 / high_conf(`≥0.70`) 162 | 全 279 张均有 `conf≥0.20` 预填框 |

说明：
- 6 个高可见度组合（`front/AC5`、`side/AC5`、`side/AC6`、`front/AC7`、`front/AC8`、`side/AC7`）每司机选 2 帧（间隔 ≥15 帧）：优先取 1 帧 `0.20–0.70` 边界帧，另取 1 帧按时间分布的可见帧。
- 遮挡率较高的 `front/AC6`（每司机最多 1 帧）和 `side/AC8`（每司机最多 2 帧）仅从 `e78 ≥ 0.20` 帧中选取（`side/AC8` 共 69 帧，有 1 位司机仅 1 帧满足）。

## 怎么标（与前几轮同一标准）

- 打开目录逐张核对预填框：
  - **框准确**：直接过；
  - **框偏了/漏手/漏手机**：`texting` 框持机手和手机（不含扶方向盘的手），`calling` 框持机手、手机及附近脸部；多余误报框删掉；
  - **手机确实看不见或不明显（或其实是误报无手机）**：**删掉全部框，保持空 JSON**，导出时会自动整张排除，不当背景；
  - **判断不了**：在 `exclusions.csv` 加一行 `id,原因`。

审完告诉助手。导出时按框归类（有框 → 正样本；无框 → 整张排除），合并到 `train_targeted_round3` 产出第 4 轮训练集（`val` 不变）。`review_status.csv` 不用手填。

## 文件

`manifest.csv` 选样清单；`review_initial_hashes.json` 初始 JSON 哈希；`mining_scores.jsonl` 36,297 帧挖掘打分；`summary.json` 统计与权重哈希。
