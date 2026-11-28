# 场景 C Phase 2：车内手机紧框审核目录（`phone_tight_review_20261127`）

> **当前状态：`awaiting_human_review_not_training_ready`（无 `data.yaml`，不可直接训练）**

## 1. 目录与批次

- 训练集候选（`train`，**456 张**，含 `COCO yolo11s` ROI 预填框）：
  - `review/train/train_3mdad_front_01/`：140 张（3MDAD 正面 `AC5..AC8`，覆盖 35 位训练司机）
  - `review/train/train_3mdad_side_01/`：134 张（3MDAD 侧面 `AC5..AC8`，覆盖 35 位训练司机）
  - `review/train/train_statefarm_01/`：182 张（State Farm `c1..c4`，覆盖 23 位训练司机）
- 验证集候选（`val`，**71 张**，**故意无模型预填**）：
  - `review/val/val_3mdad_01/`：71 张（3MDAD 独立 5 位 `val` 司机 `front/side` `AC5..AC8`）

## 2. X-AnyLabeling 人工审核规范

1. **类别统一为 `phone`**：所有矩形框标签必须是 `phone`（不要使用 `texting` / `calling`）。
2. **只框手机本体紧框**：四边紧贴可见手机机身/手机壳；**不再包含手掌、手腕或人脸**。
3. **遮挡判定边界**：
   - 若机身局部被手指握住遮挡，但仍能明确看到机身边缘、屏幕或手机壳轮廓，正常框出可见机身外接矩形；
   - 若手机被手掌/身体完全遮挡或像素糊到无法辨认（只能靠姿势猜），**直接删空全部框并保存**（导出时会整张排除，**绝不作为背景**）。
4. **`val_3mdad_01` 故意无预填**：为保持验证集无偏，请从零框出可见手机或确认无框排除。
