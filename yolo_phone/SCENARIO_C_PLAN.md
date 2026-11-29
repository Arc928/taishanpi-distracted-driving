# 场景 C 后续实施计划：通用单类 `phone` 检测 + 姿态几何规则 + RKNN 部署

> **核心思路**：感知与决策解耦——用 YOLO11n 专注检测场景无关的物理实体 `0: phone`（紧贴手机本体框），再结合轻量化人体姿态 / 人脸几何位置与时序状态机判定 `texting` / `calling` 并锁定驾驶员。

---

## 1. 背景与当前进度（截至 2026-11-30）

### 1.1 路线动机与原型验证结论
- **原有端到端方案瓶颈**：现线上端到端基线第 3 轮 `e78`（双类 `{0: texting, 1: calling}`）在 State Farm（`96/96` + `92/92`）和 3MDAD `test`（`mAP50 0.942`）表现稳定，但跨出这两套固定车内环境后泛化明显下降。
- **2026-11-19 零微调原型验证结论**（见 `experiments/prototype_scenario_c_20261119/results/report.json`）：
  - **姿态与几何规则过关**：`yolo11n-pose` 在 1,539 张评测图上人体检出率 **99.8%–100%**；只要检出手机，未调参的几何规则区分 `texting` / `calling` 准确率达 **98.3%–100%**（外部集、State Farm）和 **85.4%–90.9%**（3MDAD）。
  - **跨场景显著占优**：在外部未见集（647 张非 State Farm 图片）上，端到端 `e78 @0.20` 仅命中 `26/56 texting + 34/79 calling`（误报 `7/512`），而零微调 COCO `yolo11s + pose @0.25` 达到 `45/56 + 65/79`（其中手机竖拍子集 `calling 49/55`，误报 `1/367`）。
  - **零微调 COCO 短板**：① 80 类 `yolo11n` 容量被无关类别摊薄；② 3MDAD 暗光斜持小手机（尤其侧面 `1/59`）漏检多；③ 外部 `other_activities` 中深色水瓶/食物凑近嘴边易误报为手机。

### 1.2 当前完成状态
已完成 **Phase 1（`phone_det_v0`）、Phase 2（`phone_det_v1` 训练与三基准验收）以及 Phase 3（规则封装、`local_demo` 双模式上线、ONNX/RKNN 混合量化转换与泰山派 RK3566 实体 NPU 联调验收）**：
- **Phase 1（已完成）**：`core/labels.py` 与 `train.py` 支持 `task: phone_det`（`{0: phone}`）；拉取 `coco_phone` 并构建 `phone_det_v0`；RTX 5080 训练归档后发现并实证了无配对正样本的车内域-标签捷径陷阱（详见 `experiments/phone_det_v0_20261126/README.md`）。
- **Phase 2（已完成）**：完成 527 张车内手机紧框审核（`phone_tight_review_v1`，留存 `train 420 / val 66`），扩充 COCO 困难负样本至 6,000 张并均衡导出 `phone_det_v1`（`train 11,523 / val 554`，防泄漏 0 重合）；RTX 5080 80 轮训练产出 `e74 best.pt`（SHA-256 `2a5f63b3…`，`val` 选定默认阈值 `0.40`），三基准一次性验收均彻底消除域捷径塌陷（详见 `experiments/phone_det_v1_20261127/README.md`）。
- **Phase 3（已完成）**：
  - 抽取 `core/scenario_c.py`（含零 PyTorch 依赖 `extract_primary_person_from_arrays()`）并完成方案 A 几何规则收紧（`3MDAD val` 规则准确率 `82.1% → 95.5%`）；`config/current.yaml` 保留 `e78` 基线并新增 `default_engine: scenario_c`，`local_demo` 上线双模式实时切换。
  - 新增 `deploy_rknn/` 工具链与 `tests/test_deploy_rknn.py`（全仓 64 项单测通过）：在 Linux `x86_64`（`rknn-toolkit2==2.3.2`）完成 `phone_v1_rk3566_i8.rknn`（INT8）与 `yolo11n_pose_rk3566_hybrid.rknn`（`cv4_head` 混合量化）编译；配合 `deploy_rknn/temporal.py` 时序防抖、`--pose-interval 3` 姿态跳帧与位移刷新、三线程异步采集/编码流水线以及板端 C 零拷贝 `librknn_zc.so`，在泰山派 RK3566（`librknnrt.so v2.3.2` + `/dev/dri/renderD128` + Astra Pro Plus `/dev/video0`）实测空载 **`21.41 FPS`**（`46.64 ms`）、持机 **`15.09 FPS`**（`66.15 ms`）、`VmRSS` `83.7 MiB`，`val_smoke` 与 `RKNNLite` 20/20 一致（相对 FP32 参考 `19/20`，详见 `deploy_rknn/README.md` 与 `AGENTS.md` 第 23、25 节）。

### 1.3 工程红线（全程严格遵守）
1. **双轨并行，不破坏基线**：保留原有 `{0: texting, 1: calling}` 数据集、`config/current.yaml`（线上 `e78`，`b9a3dad9…`）及既有行为模型评估脚本；场景 C 单独建数据集、实验与权重。
2. **严格防泄漏与评估纪律**：`val` 用于选模与定阈值；**外部 647 张、3MDAD `test` 440 张、State Farm `eval` 452 张**三套留出基准绝不进入训练，也不用于调参或挑权重。
3. **登记表与单测门禁**：所有新数据集必须登记至 `config/datasets.yaml`，保持绝对路径 `data.yaml`（项目内），且每次改动后 `yolo_phone/tests/` 全部单测须保持 100% 通过。

---

## 2. Phase 1 收尾：`phone_v0` 训练、回传与三基准验收（当前阶段）

### 2.1 Windows RTX 5080 训练
1. 将 `transfer/yuAn-windows-phone-v0.zip` 拷贝至 Windows 主机并解压到独立目录 `yuAn-windows-phone/`（勿混入之前双类训练的 `dataset/` 或 `runs/`）。
2. 首次配置运行 `setup_env.bat`；若复用已有 `.venv`（Python 3.10–3.12 + CUDA `cu128` PyTorch + `ultralytics==8.4.172`），直接执行：
   ```powershell
   .venv\Scripts\Activate.ps1
   python verify_windows.py
   python train_windows.py --plan plan_phone_v0.yaml --dry-run
   python train_windows.py --plan plan_phone_v0.yaml
   ```
   - 确认 `--dry-run` 输出 `CUDA 可用：NVIDIA GeForce RTX 5080` 与 `dataset_manifest_sha256: 22fc2c5aa48a19a4a05e1fddd8f82d77a0b523869ef6fb0a6109c6dfa184e96d`；80 轮预计耗时 **25–35 分钟**。

### 2.2 产物回传与归档
1. 将 Windows 产出的 `runs/phone_det_v0_20261126_yolo11n/` 拷贝回 `yolo_phone/runs/`。
2. 将 `result.json` 与 `resolved_plan.json` 拷贝回 `yolo_phone/experiments/phone_det_v0_20261126/`。
3. 核对 `best.pt` 与 `last.pt` 哈希无误后，清理中间检查点 `epoch*.pt` 节省空间。

### 2.3 `val` 检查与三基准一次性验收
1. **先看固定 `val`（488 张）**：检查 `results.csv`、`BoxPR_curve.png` / `BoxR_curve.png`、以及在 `val`（含 200 张 COCO 困难负样本 + 99 张 3MDAD 背景）上的假阳性分布，确定 `phone_v0` 的候选置信度阈值。
2. **三基准同台对比**：运行已扩展的评估脚本，将 `phone_v0` 与线上 `e78`、零微调 COCO 基线在外部 647 张、3MDAD `test` 440 张、State Farm `eval` 452 张上对比：
   ```bash
   ./.venv/bin/python -u yolo_phone/experiments/prototype_scenario_c_20261119/verify_scenario_c.py \
     --phone-model phone_v0=yolo_phone/runs/phone_det_v0_20261126_yolo11n/weights/best.pt \
     --output yolo_phone/experiments/prototype_scenario_c_20261119/results_phone_v0
   ```
3. **重点诊断指标（指导 Phase 2）**：
   - 外部 `other_activities` 水瓶/食物误报是否显著下降；
   - 外部集 `yolo11n` 单类微调后是否追平或超过零微调 `yolo11s`；
   - 3MDAD 侧面/暗光小手机与 State Farm 的漏检还剩哪些，直接审阅生成的 `mdad_test_phone_v0_misses.csv` 与拼图。
4. **Phase 1 验收结论与 Phase 2 修正（2026-11-27 已完成）**：
   - `phone_v0`（`e75 best.pt`）在 `phone_det_v0` `val` 上小目标召回较官方 `yolo11n` 翻倍（`15/76 → 37/76`），在 `external_non_sf` 上以 `39/56 + 59/79 @0.25`（`@0.50` `33/56 + 43/79`, bg_FP `8/512`）显著超越 `e78`（`26/56 + 34/79`）。
   - **暴露关键陷阱**：因 `phone_det_v0` 中 3MDAD（1,398）与 State Farm（528）全为纯背景、正样本全来自 COCO，模型学到“车内固定机位 $\Rightarrow$ 无手机”的域捷径，导致 `mdad_test` 暴跌至 `2/98 + 3/94`、`statefarm_eval` 暴跌至 `13/96 + 0/92`（已由 3MDAD `val` `epoch0→10→20` 复测实证）；且外部无 80 类互斥后智能手表/深色水瓶误报升高。
   - **修正红线**：Phase 2 严禁向训练集混入无正样本配对的独立域背景；车内紧框预填禁止使用 `phone_v0`，改用 `COCO yolo11s`；同步扩充 COCO 困难负样本（手表/水瓶/杯子/车内人像）压低正样本先验比例。

---

## 3. Phase 2：`phone_v1` 车内小手机紧框补强与目标域适配

**目标**：在不丢失外部跨场景泛化能力的前提下，定向补齐 `phone_v0` 暴露的车内暗光/斜握小手机漏检，以及实际演示摄像头的域差异。

### 3.1 车内小手机紧框定向选样与 ROI 预标
- 新建脚本 `yolo_phone/prepare_phone_tight_review.py`：
  - **选样范围**：仅读取 State Farm（23 位 `train` 司机）与 3MDAD（35 位 `train` 司机）的源正样本；同时从 3MDAD `val`（5 位司机）源正样本中抽取 **60–80 张**同步标紧框，使 `val` 能真实度量车内小手机紧框召回与 `mAP`。
  - **选样数量与偏向**：`train` 抽取 **300–500 张**，优先抽取 `COCO yolo11s` 低置信或困难样本（覆盖 3MDAD 侧面 AC5/6/7/8、正面 AC6 与 State Farm 侧视斜持）。
  - **提效预填方案（修正）**：**禁止用 `phone_v0` 预填 3MDAD/State Farm**（已受域捷径抑制），改利用原有数据集已审核的行为大框作为 ROI，裁剪放大 **2×–3×** 后用 **`COCO yolo11s`** 推理出紧贴手机的候选框，再映射回原图坐标生成 X-AnyLabeling JSON（无自动接受标签）；同时扩充 COCO 困难负样本（手表/水瓶/杯子/车内人像），且不再混入无正样本配对的独立域背景。

### 3.2 人工审核规范
- 在 X-AnyLabeling 中逐张复核：
  - **框定范围**：只框**紧贴手机本体**（含手机壳），**不再包含整只手掌或人脸**；
  - **不可见排除**：手机完全不可见或被手掌遮挡到无法分辨的源正样本，**直接删空排除、绝不作为背景**；
  - 保留审核前基线哈希与 `human_review_receipt.json` 完成回执。

### 3.3 可选但强烈推荐：目标摄像头实拍补充
- 若最终演示或落地需要面对电脑前置摄像头 / 泰山派外接 USB 摄像头正面视角，建议同步采集 **100–200 张**真实目标摄像头样本：
  - 覆盖不同人员、衣着、光照（室内顶灯/侧光/弱光）、距离、持机手势（竖握/横握/贴耳/斜放）与不同手机壳；
  - 包含托腮、喝水、拿深色水杯/眼镜/遥控器等易混淆负样本；
  - **严格按人划分**：留出 1–2 人作为目标域独立校验集，其余并入训练集。

### 3.4 构建 `phone_det_v1`、训练与对比验收
- 扩展或新建导出脚本合并 `phone_det_v0` + 已审车内紧框（+ 可选实拍）生成 `data/phone_det_v1_<日期>/`，执行全量司机与三基准 SHA-256 防泄漏检查并登记至 `config/datasets.yaml`。
- 同步更新 `transfer/yuAn-windows-phone/` 打包上 RTX 5080 训练 `phone_v1`。
- **Phase 2 验收预期**：外部跨场景集继续大幅领先 `e78`，3MDAD `test` 与 State Farm `eval` 召回率追近 `e78` 且背景误报持平或更低。

---

## 4. Phase 3：规则引擎封装、`local_demo` 接入与泰山派 RKNN 部署

### 4.1 规则与时序状态机封装（`yolo_phone/core/scenario_c.py`）
- 将原型脚本中的几何规则抽取为独立模块并补充单元测试：
  - **驾驶员锁定**：多张人脸时按驾驶位 ROI / 主画面最大人脸锁定驾驶员，过滤后排/副驾乘客持机；
  - **尺度归一化判定**：以人脸宽度/耳距归一化距离区分 `calling`（靠近脸颊/耳朵高度）与 `texting`（低于头部且位于躯干前侧）；若需微调正面高位打字阈值边界，仅依据 `val` 调整；
  - **非手持误报过滤**：结合手腕关键点距离（`pose` 模式）或连续静止位置屏蔽（针对导航支架/桌面放置手机）；
  - **视频流时序防抖**：引入滑窗投票（如近 10 帧命中 ≥60% 才告警）与滞回机制，消除单帧抖动误报。

### 4.2 本机 `local_demo` 接入双模式对比
- 扩展 `yolo_phone/local_demo/server.py` 与前端界面，增加检测方案切换开关（现有端到端 `e78` vs 场景 C `phone_v1 + pose`），便于使用本机摄像头、图片与视频直观看对比效果。
- 待场景 C 在三套离线基准与本机实时演示均确认占优后，再评估是否更新线上默认配置并更新 `AGENTS.md` / `README.md`。

### 4.3 泰山派（RK3566 / RKNN）端侧部署
依据项目资料 `work/rknn-zoo.md` 中的 RK3566 INT8 实测基准，采用**按需触发双模型架构**以兼顾准确率与端侧帧率：

| 角色 | 推荐模型（640×640 / 320×320 INT8） | RK3566 参考帧率 / 单帧耗时 | 说明 |
|---|---|---|---|
| **常驻主模型** | `phone_v1`（`yolo11n`） | ~**20.6 FPS**（~48.5 ms） | 每帧常驻推理，未检出手机时不触发第二模型 |
| *备选提速主干* | *若端侧帧率不够可重训 `yolov8n`* | ~**34.0 FPS**（~29.4 ms） | 保留后续提速切换余地 |
| **按需模型（轻量首选）** | `RetinaFace_mobile320`（320×320） | ~**156.4 FPS**（~**6.4 ms**） | 仅在检出手机帧触发，总耗时仅约 55 ms（~18 FPS） |
| **按需模型（防支架首选）** | `yolov8n-pose`（640×640） | ~**22.6 FPS**（~44.2 ms） | 带耳/眼/肩/手腕关键点，可直接过滤支架/桌上非手持手机 |

**转换与板端验收步骤**：
1. **ONNX 导出**：按 `airockchip/ultralytics_yolo11`（`rknn_model_zoo` 兼容导出方式）将 `phone_v1` `best.pt` 导出为静态 `640×640` ONNX（含 RKNN 友好的检测头后处理拆分）。
2. **INT8 量化与仿真**：从 `phone_det_v1` 训练集抽取 100–200 张涵盖室内外、车内暗光、正侧视的代表图作为量化校准集，用 `rknn-toolkit2` 生成 INT8 `.rknn`，在 PC 模拟器对比 `.pt` / FP16 / INT8 精度掉点。
3. **板端联调**：在泰山派上通过 `rknn-toolkit-lite2`（Python）或 RKNN C++ Runtime 串起“摄像头拉流 → `phone_v1` NPU 推理 → 按需触发人脸/姿态 NPU 推理 → `scenario_c` 状态机告警”，实测连续运行延迟、NPU 占用与温度表现。

---

## 5. 阶段进度清单（Checklist）

### Phase 1：零人工成本基线 `phone_v0`
- [x] `core/labels.py` 与 `train.py` 扩展支持 `task: phone_det` 及单测
- [x] 拉取 COCO 2017 `cell phone` 正样本 + 困难负样本（`coco_phone`）
- [x] 构建并登记 `phone_det_v0_20261126`（`train 8,179 / val 488`，防泄漏全通过）
- [x] 生成并校验 Windows RTX 5080 自包含包 `transfer/yuAn-windows-phone-v0.zip`
- [x] 在 RTX 5080 上跑完 `phone_v0` 80 轮训练并回传权重与日志
- [x] 完成 `val` 阈值分析与三基准（外部 647 / 3MDAD 440 / State Farm 452）对比，导出漏检清单

### Phase 2：车内紧框补强 `phone_v1`
- [x] 实现 `prepare_phone_tight_review.py`（ROI 放大预填紧框），生成 `train` 456 + `val` 71 待审包
- [x] X-AnyLabeling 完成车内小手机紧框审核（保留 `train 420 / val 66`，不可见删空排除 41 张）
- [ ] （可选）采集并审核 100–200 张目标前置摄像头实拍图及困难负样本
- [x] 扩充 COCO 困难负样本至 6,000 张，导出并登记 `phone_det_v1`（`train 11,523 / val 554`），生成 `transfer/yuAn-windows-phone-v1.zip`
- [x] 在 RTX 5080 上跑完 `phone_v1` 训练并完成三基准回归验收（`e74 best.pt`，`val` 选定阈值 `0.40`；`external_non_sf 100/135`、`mdad_test 131/192 (raw 150)`、`statefarm_eval 137/188`，见 `experiments/phone_det_v1_20261127/README.md`）

### Phase 3：工程化、演示与泰山派部署
- [x] 封装 `core/scenario_c.py`（几何判定 + `require_wrist` 手持校验 + 辅助线输出）及 `deploy_rknn/temporal.py` 时序状态机防抖与单测
- [x] `local_demo` 接入 `e78` / 场景 C 双模式实时对比（默认 `scenario_c`，支持实时切换与辅助线/防支架开关）
- [x] 完成 `phone_v1`（INT8）+ `yolo11n-pose`（`cv4_head` 混合量化）ONNX→RKNN 转换与 20 张 `val_smoke` 实体 NPU 精度验收（`phone` 10/10、`mean_iou 0.9732`、端到端一致 `19/20`）
- [x] 泰山派 RK3566 板端实时摄像头（Astra Pro Plus `/dev/video0`）推流联调与帧率验收（`RKNNLite` 空载 `17.00 FPS` / 持机 `11.86 FPS`，升级三线程并发 + C 零拷贝 `librknn_zc.so` 后空载 **`21.41 FPS`**、持机 `--pose-interval 3` **`15.09 FPS`**、`VmRSS 83.7 MiB`）

---

## 6. 主要风险与应对预案

| 风险点 | 触发迹象 | 应对措施 |
|---|---|---|
| **极度遮挡漏检上限** | 补完车内紧框后，`phone_v1` 在侧视手挡住手机 70%+ 时仍偏弱 | 在 Phase 2 多纳入部分“手握露出边角”样本；若某业务场景下确实大量完全遮挡，评估保留原 `e78` 端到端模型作为该固定车内机位的备选，或用时序平滑兜底 |
| **非手持手机误报** | 车内导航支架或桌面放手机持续触发 `texting` | 按需触发模型选用 `yolov8n-pose`，启用“手机框靠近手腕”约束，或增加静态目标连续多帧位置不动过滤 |
| **INT8 量化后小手机掉点** | 转 `.rknn` INT8 后 3MDAD 小目标召回明显下降 | 校准集覆盖暗光小手机样本；必要时对检测头输出敏感层采用混合量化（`FP16`）或微调量化后阈值 |
| **数据泄漏与评估污染** | 补标抽样或实拍图混入 `test` / `eval` 司机或重复图像 | 复用 `check_disjoint` 与三基准 SHA-256 强制门禁，任何脚本写盘前阻断重合样本 |
