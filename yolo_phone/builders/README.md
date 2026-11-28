# 一次性数据集构建脚本

这些脚本都已执行完毕，产物登记在 `config/datasets.yaml`，现在保留只为说明数据来源，日常流程不需要运行。
现有输出目录一律拒绝覆盖；重跑须指定新输出名。

| 脚本 | 生成的数据（登记表 id） |
|---|---|
| `prepare_dataset.py` | `statefarm_base_1of8`：State Farm 1/8 抽样与 3 司机独立 eval |
| `prepare_multiview.py` | `mdad_selection_v1`：3MDAD 选样、司机划分与待审候选 |
| `export_multiview.py` | `train_mixed_v1`：首个混合训练集（从审核目录整目录导出） |
| `prepare_test_review.py` | `mdad_test_review_baseline`：3MDAD test 审核前基线 |
| `prepare_targeted_round.py` | `targeted_round2_review`：第 2 轮针对性补充审核目录（正面 AC6、侧面 AC8、困难背景） |
| `prepare_targeted_round3.py` | `targeted_round3_review`：第 3 轮针对性补充审核目录（e52 漏检 AC6 + 困难背景） |
| `prepare_targeted_round4.py` | `targeted_round4_review`：第 4 轮可见正样本回补审核目录（平衡困难背景比例） |
| `fetch_coco_phone.py` | 按需下载 COCO 2017 `cell phone` 正样本与易混淆困难负样本到 `~/Downloads/coco2017_phone_subset` |
| `build_phone_dataset.py` | `phone_det_v0`：场景 C Phase 1 单类 `phone` 训练集（COCO 子集 + 复用车内背景） |
| `prepare_phone_tight_review.py` | `phone_tight_review_v1`：场景 C Phase 2 车内手机紧框审核目录（ROI 预填） |
| `export_phone_v1.py` | `phone_det_v1`：场景 C Phase 2 均衡单类 `phone` 训练集（COCO 扩充 + 车内紧框与均衡背景） |

各数据目录 README 与早期记录中写的旧命令（如 `yolo_phone/export_multiview.py`、`yolo_phone/prepare_targeted_round*.py`、`yolo_phone/export_phone_v1.py`）现对应本目录下同名脚本。
