# Phase 4A 人脸感知模型（不纳入 Git 二进制跟踪）

以下 ONNX 与 RKNN 模型文件已通过 `.gitignore` 的 `*.onnx` / `*.rknn` 规则忽略二进制文件，仅在本说明与 `config/current.yaml` 记录精确来源与 SHA-256：

| 文件 | 用途 | 字节数 | SHA-256 | 来源 |
|---|---|---:|---|---|
| `RetinaFace_mobile320.onnx` | 320×320 轻量人脸与 5 点定位 | 1,715,779 | `1061ac88e7c833cf058c3e8eb50367dc5e3daadcc14967b5dede8ac4409b86fa` | Rockchip `rknn_model_zoo` 官方提供链接 |
| `2d106det.onnx` | 192×192 106 点人脸关键点对齐 | 5,030,888 | `f001b856447c413801ef5c42091ed0cd516fcd21f2d6b79635b1e733a7109dbf` | InsightFace `buffalo_l` (`2d106det.onnx`) |
| `retinaface_mobile320_rk3566_i8.rknn` | RK3566 人脸检测（**默认推荐**，INT8） | 643,875 | `a5267158f3e942fcb7898e10b3985ba35d512933d380e3f869c482b842324a11` | `rknn-toolkit2 2.3.2` 转换自 `RetinaFace_mobile320.onnx` |
| `retinaface_mobile320_rk3566_fp16.rknn` | RK3566 人脸检测（备选全 FP16） | 1,053,500 | `081dfed54dca0e155ab0720ee9ae9f92a77890db4c2f465bcbb83a307aa7bb44` | `rknn-toolkit2 2.3.2` 转换自 `RetinaFace_mobile320.onnx` |
| `landmark_2d106_rk3566_fp16.rknn` | RK3566 106 关键点（**默认推荐**，FP16） | 2,590,060 | `41b4d364a222a64f99e41c17120910115f732cb947dc0fe742d28b40bf60ba55` | `rknn-toolkit2 2.3.2` 转换自 `2d106det_static.onnx` |
| `landmark_2d106_rk3566_i8.rknn` | RK3566 106 关键点（备选高速 INT8） | 1,381,830 | `988f203054c561fdeacb2a61c4dad05a2eb01105ba273e3aee115a1483dd0bd7` | `rknn-toolkit2 2.3.2` 转换自 `2d106det_static.onnx` |
