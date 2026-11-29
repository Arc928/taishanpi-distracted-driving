#!/usr/bin/env python3
"""Build a lightweight Grok Bot bundle focused on hybrid-quantizing yolo11n_pose_rknn.onnx."""
from __future__ import annotations

import argparse
import shutil
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
ROOT = BASE.parent


def _write_hybrid_readme(out_dir: Path) -> None:
    text = """# Grok Bot `yolo11n-pose` 混合量化转换包 (`rknn_pose_hybrid_bundle`)

用于解决 `yolo11n-pose` 全 INT8 关键点掉点（`11.18 px`）而全 FP16 实机偏慢（`165 ms`）的问题：
将骨干与特征融合保持 **INT8**，仅将关键点分支 (`cv4` / `kpt_*`) 保留 **FP16**，并自动在 PC 模拟器对比三种配置：
1. `kpt_out`：仅最后 3 个关键点输出卷积 (`cv4.*.2` / `kpt_0..2`) 用 FP16（最快，优先尝试）
2. `cv4_head`：整个关键点分支 (`cv4.*` + `kpt_0..2`) 用 FP16（精度最稳）
3. `auto_plus_kpt`：`rknn-toolkit2` 自动混合精度提案 + `kpt_out` 用 FP16

## 1. 给 Grok Bot 的一键提示词

### 方式 A：上传本压缩包 `rknn_pose_hybrid_bundle.zip`
> 请解压 `rknn_pose_hybrid_bundle.zip`，进入 `rknn_pose_hybrid_bundle` 目录按顺序执行：
> 1. `chmod +x setup_grok_env.sh && ./setup_grok_env.sh`
> 2. `.venv_rknn/bin/python convert_pose_hybrid.py --target rk3566`
> 请把终端里三个混合量化候选模型的对比结果告诉我，并把 `rknn_hybrid_output/` 下的 `.rknn` 模型与 `hybrid_pose_report.json` 发给我下载。

### 方式 B：如果你之前在 Grok Bot 里还保留着 `rknn_convert_bundle` 环境
直接把 `convert_pose_hybrid.py` 上传进原有的 `rknn_convert_bundle/` 目录，然后执行：
```bash
.venv_rknn/bin/python convert_pose_hybrid.py --target rk3566
```

## 2. 产物说明（全部在 `rknn_hybrid_output/`）

- `yolo11n_pose_rk3566_hybrid_kpt_out.rknn`
- `yolo11n_pose_rk3566_hybrid_cv4_head.rknn`
- `yolo11n_pose_rk3566_hybrid_auto_plus_kpt.rknn`
- `yolo11n_pose_rk3566_hybrid.rknn`（自动挑选的最优推荐拷贝）
- `hybrid_pose_report.json` & `pose_*.quantization.cfg`
"""
    (out_dir / 'HYBRID_README.md').write_text(text, encoding='utf-8')


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--src-bundle', type=Path, default=ROOT / 'transfer' / 'rknn_convert_bundle')
    parser.add_argument('--output', type=Path, default=ROOT / 'transfer' / 'rknn_pose_hybrid_bundle')
    args = parser.parse_args()

    src_bundle = args.src_bundle.resolve()
    pose_onnx = src_bundle / 'models' / 'yolo11n_pose_rknn.onnx'
    calib_pose_dir = src_bundle / 'calib_pose'
    calib_pose_txt = src_bundle / 'calib_pose.txt'
    val_smoke_dir = src_bundle / 'val_smoke'
    val_smoke_ref = src_bundle / 'val_smoke_ref.json'

    for required in (pose_onnx, calib_pose_dir, calib_pose_txt, val_smoke_dir, val_smoke_ref):
        if not required.exists():
            raise FileNotFoundError(
                f'Missing required artifact {required}. Run prepare_convert_bundle.py first.'
            )

    # Also keep convert_pose_hybrid.py synced inside rknn_convert_bundle/ for convenience
    shutil.copyfile(HERE / 'convert_pose_hybrid.py', src_bundle / 'convert_pose_hybrid.py')

    out_dir = args.output.resolve()
    zip_path = out_dir.with_suffix('.zip')
    if out_dir.exists():
        shutil.rmtree(out_dir)
    if zip_path.exists():
        zip_path.unlink()

    (out_dir / 'models').mkdir(parents=True, exist_ok=True)
    shutil.copyfile(pose_onnx, out_dir / 'models' / 'yolo11n_pose_rknn.onnx')
    shutil.copytree(calib_pose_dir, out_dir / 'calib_pose')
    shutil.copyfile(calib_pose_txt, out_dir / 'calib_pose.txt')
    shutil.copytree(val_smoke_dir, out_dir / 'val_smoke')
    shutil.copyfile(val_smoke_ref, out_dir / 'val_smoke_ref.json')

    for src, dst, exe in (
        (HERE / 'convert_pose_hybrid.py', out_dir / 'convert_pose_hybrid.py', False),
        (HERE / 'setup_grok_env.sh', out_dir / 'setup_grok_env.sh', True),
        (HERE / 'rknn_postprocess.py', out_dir / 'rknn_postprocess.py', False),
        (BASE / 'core' / 'scenario_c.py', out_dir / 'scenario_c.py', False),
    ):
        shutil.copyfile(src, dst)
        if exe:
            dst.chmod(0o755)

    _write_hybrid_readme(out_dir)

    with zipfile.ZipFile(zip_path, 'w', compression=zipfile.ZIP_DEFLATED) as zf:
        for file_path in sorted(out_dir.rglob('*')):
            if file_path.is_file():
                arcname = Path(out_dir.name) / file_path.relative_to(out_dir)
                zf.write(file_path, arcname)

    with zipfile.ZipFile(zip_path, 'r') as zf:
        bad = zf.testzip()
        if bad is not None:
            raise RuntimeError(f'Corrupt zip entry: {bad}')

    size_mb = zip_path.stat().st_size / (1024 * 1024)
    print(f'Hybrid pose bundle ready: {out_dir} ({size_mb:.2f} MB zip: {zip_path})', flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
