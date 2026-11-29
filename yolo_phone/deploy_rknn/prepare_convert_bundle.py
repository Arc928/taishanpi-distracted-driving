#!/usr/bin/env python3
"""Build a self-contained Linux x86_64 RKNN conversion bundle for Grok Bot.

Includes:
  - Split-head ONNX models (phone_v1_rknn.onnx, yolo11n_pose_rknn.onnx)
  - Stratified 640x640 pre-letterboxed INT8 calibration subsets strictly from train
  - 20 val_smoke reference images strictly from val + FP32 ONNX reference outputs
  - Anti-leakage SHA-256 verification against 3MDAD test and State Farm eval
  - Standalone convert_rknn.py + setup_grok_env.sh + GROK_CONVERT_README.md

Output:
  transfer/rknn_convert_bundle/ and transfer/rknn_convert_bundle.zip
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import shutil
import sys
import zipfile
from pathlib import Path

import cv2
import onnxruntime as ort

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
ROOT = BASE.parent
if str(BASE) not in sys.path:
    sys.path.insert(0, str(BASE))

from core import config as current_config  # noqa: E402
from core import registry  # noqa: E402
from core.io import csv_rows, digest, write_json  # noqa: E402
from core.scenario_c import classify_phones_with_pose, extract_primary_person_from_arrays  # noqa: E402
from deploy_rknn.export_rknn_onnx import export_split_onnx, verify_onnx_equivalence  # noqa: E402
from deploy_rknn.rknn_postprocess import (  # noqa: E402
    decode_phone_outputs,
    decode_pose_outputs,
    letterbox_bgr,
    prepare_onnx_input,
)


def _sample_group(rows: list[dict], count: int, seed: int) -> list[dict]:
    items = sorted(rows, key=lambda r: r['id'])
    if len(items) < count:
        raise ValueError(f'Not enough samples in group: need {count}, got {len(items)}')
    rng = random.Random(seed)
    rng.shuffle(items)
    return items[:count]


def _load_protected_hashes() -> dict[str, set[str]]:
    mdad_test_hashes = {
        r['image_sha256']
        for r in csv_rows(registry.path('mdad_selection_v1') / 'manifest.csv')
        if r['split'] == 'test'
    }
    sf_eval_json = json.loads(
        (registry.path('statefarm_base_1of8') / 'eval_files_sha256.json').read_text(encoding='utf-8')
    )
    sf_eval_hashes = {
        sha for rel, sha in sf_eval_json.items() if rel.startswith('images/val/')
    }
    if len(mdad_test_hashes) != 440 or len(sf_eval_hashes) != 452:
        raise RuntimeError(
            f'Unexpected protected set counts: mdad_test={len(mdad_test_hashes)}, sf_eval={len(sf_eval_hashes)}'
        )
    return {'mdad_test': mdad_test_hashes, 'statefarm_eval': sf_eval_hashes}


def _select_calibration_and_smoke(ds_root: Path, seed: int = 42) -> tuple[list[dict], list[dict], list[dict]]:
    rows = csv_rows(ds_root / 'manifest.csv')
    train_rows = [r for r in rows if r['split'] == 'train']
    val_rows = [r for r in rows if r['split'] == 'val']

    calib_phone = (
        _sample_group([r for r in train_rows if r['source'] == '3mdad' and r['role'] == 'incar_positive' and r['view'] == 'front'], 30, seed + 1)
        + _sample_group([r for r in train_rows if r['source'] == '3mdad' and r['role'] == 'incar_positive' and r['view'] == 'side'], 30, seed + 2)
        + _sample_group([r for r in train_rows if r['source'] == '3mdad' and r['role'] == 'incar_background' and r['view'] == 'front'], 15, seed + 3)
        + _sample_group([r for r in train_rows if r['source'] == '3mdad' and r['role'] == 'incar_background' and r['view'] == 'side'], 15, seed + 4)
        + _sample_group([r for r in train_rows if r['source'] == 'statefarm' and r['role'] == 'incar_positive'], 25, seed + 5)
        + _sample_group([r for r in train_rows if r['source'] == 'statefarm' and r['role'] == 'incar_background'], 15, seed + 6)
        + _sample_group([r for r in train_rows if r['source'] == 'coco_phone' and r['role'] == 'positive'], 15, seed + 7)
        + _sample_group([r for r in train_rows if r['source'] == 'coco_phone' and r['role'] == 'hard_negative'], 15, seed + 8)
    )

    calib_pose = (
        _sample_group([r for r in train_rows if r['source'] == '3mdad' and r['view'] == 'front'], 35, seed + 11)
        + _sample_group([r for r in train_rows if r['source'] == '3mdad' and r['view'] == 'side'], 35, seed + 12)
        + _sample_group([r for r in train_rows if r['source'] == 'statefarm'], 30, seed + 13)
        + _sample_group([r for r in train_rows if r['source'] == 'coco_phone' and r['role'] == 'positive'], 20, seed + 14)
    )

    val_smoke = (
        _sample_group([r for r in val_rows if r['source'] == '3mdad' and r['role'] == 'incar_positive' and r['view'] == 'front'], 5, seed + 21)
        + _sample_group([r for r in val_rows if r['source'] == '3mdad' and r['role'] == 'incar_positive' and r['view'] == 'side'], 5, seed + 22)
        + _sample_group([r for r in val_rows if r['source'] == '3mdad' and r['role'] == 'incar_background' and r['view'] == 'front'], 2, seed + 23)
        + _sample_group([r for r in val_rows if r['source'] == '3mdad' and r['role'] == 'incar_background' and r['view'] == 'side'], 2, seed + 24)
        + _sample_group([r for r in val_rows if r['source'] == 'coco_phone' and r['role'] == 'positive'], 4, seed + 25)
        + _sample_group([r for r in val_rows if r['source'] == 'coco_phone' and r['role'] == 'hard_negative'], 2, seed + 26)
    )
    return calib_phone, calib_pose, val_smoke


def _write_letterboxed_calib(
    rows: list[dict],
    ds_root: Path,
    bundle_dir: Path,
    subdir: str,
    list_filename: str,
    imgsz: int,
) -> list[str]:
    out_sub = bundle_dir / subdir
    out_sub.mkdir(parents=True, exist_ok=True)
    rel_paths: list[str] = []
    for r in rows:
        src = (ds_root / r['image']).resolve()
        if not src.is_file():
            raise FileNotFoundError(f'Missing calibration image: {src}')
        if digest(src) != r['image_sha256']:
            raise ValueError(f'SHA-256 mismatch for calibration image {r["id"]}')
        bgr = cv2.imread(str(src))
        if bgr is None:
            raise ValueError(f'Cannot decode calibration image {src}')
        lb_bgr, _ = letterbox_bgr(bgr, imgsz=imgsz)
        rel = f'{subdir}/{r["id"]}.jpg'
        dst = bundle_dir / rel
        ok = cv2.imwrite(str(dst), lb_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
        if not ok:
            raise RuntimeError(f'Failed writing {dst}')
        rel_paths.append(rel)
    (bundle_dir / list_filename).write_text('\n'.join(rel_paths) + '\n', encoding='utf-8')
    return rel_paths


def _build_val_smoke_and_ref(
    rows: list[dict],
    ds_root: Path,
    bundle_dir: Path,
    phone_onnx: Path,
    pose_onnx: Path,
    conf_thr: float,
    pose_conf_thr: float,
    nms_iou: float,
    imgsz: int,
) -> dict:
    smoke_dir = bundle_dir / 'val_smoke'
    smoke_dir.mkdir(parents=True, exist_ok=True)
    phone_ort = ort.InferenceSession(str(phone_onnx), providers=['CPUExecutionProvider'])
    pose_ort = ort.InferenceSession(str(pose_onnx), providers=['CPUExecutionProvider'])

    items: list[dict] = []
    for r in rows:
        src = (ds_root / r['image']).resolve()
        if digest(src) != r['image_sha256']:
            raise ValueError(f'SHA-256 mismatch for val_smoke image {r["id"]}')
        rel = f'val_smoke/{r["id"]}.jpg'
        dst = bundle_dir / rel
        shutil.copyfile(src, dst)

        bgr = cv2.imread(str(dst))
        inp, meta = prepare_onnx_input(bgr, imgsz=imgsz)
        phones = decode_phone_outputs(
            phone_ort.run(None, {'images': inp}), meta, conf_thr=conf_thr, nms_iou=nms_iou
        )
        p_boxes, p_confs, p_kxy, p_kcf = decode_pose_outputs(
            pose_ort.run(None, {'images': inp}), meta, conf_thr=pose_conf_thr, nms_iou=nms_iou
        )
        person = extract_primary_person_from_arrays(p_boxes, p_confs, p_kxy, p_kcf, min_person_conf=pose_conf_thr)
        sc = classify_phones_with_pose(phones, person, conf_thr=conf_thr, require_wrist=False)

        primary_kpts = None
        if person is not None:
            best_i = max(
                (i for i, c in enumerate(p_confs) if c >= pose_conf_thr),
                key=lambda i: (p_boxes[i][2] - p_boxes[i][0]) * (p_boxes[i][3] - p_boxes[i][1]),
            )
            primary_kpts = {
                'box': p_boxes[best_i],
                'conf': p_confs[best_i],
                'kpts_xy': p_kxy[best_i],
                'kpts_conf': p_kcf[best_i],
            }

        items.append({
            'id': r['id'],
            'image': rel,
            'source': r['source'],
            'role': r['role'],
            'view': r['view'],
            'phones': phones,
            'primary_person': primary_kpts,
            'scenario_c_labels': sorted(d['class_name'] for d in sc['detections']),
        })

    ref = {
        'imgsz': imgsz,
        'conf_thr': conf_thr,
        'pose_conf_thr': pose_conf_thr,
        'nms_iou': nms_iou,
        'count': len(items),
        'items': items,
    }
    write_json(bundle_dir / 'val_smoke_ref.json', ref)
    return ref


def _write_grok_readme(bundle_dir: Path, meta: dict) -> None:
    text = f"""# Grok Bot RK3566 模型转换包 (`rknn_convert_bundle`)

本压缩包用于把**场景 C** 的两个模型（`phone_v1` + `yolo11n-pose`）在 **Linux x86_64** 环境编译为瑞芯微 **RK3566 INT8 `.rknn`**，并在本地 RKNN 模拟器上与 Mac FP32 ONNX 基准对比掉点情况。

- 目标芯片：`rk3566`（泰山派）
- `phone_v1` 权重 SHA-256：`{meta['phone_pt_sha256'][:16]}...`（默认阈值 `{meta['conf_thr']}`）
- `yolo11n-pose` 权重 SHA-256：`{meta['pose_pt_sha256'][:16]}...`（默认阈值 `{meta['pose_conf_thr']}`）
- 校准集：`calib_phone` {meta['calib_phone_count']} 张、`calib_pose` {meta['calib_pose_count']} 张（均已预 letterbox 为 640×640，严格来自训练集，0 泄漏）
- 冒烟参考集：`val_smoke` {meta['val_smoke_count']} 张（来自独立 `val`）

## 1. 给 Grok Bot 的一键提示词

上传 `rknn_convert_bundle.zip` 后，直接对 Grok Bot 发下面这段话即可：

> 请解压我上传的 `rknn_convert_bundle.zip`，进入 `rknn_convert_bundle` 目录后按顺序执行：
> 1. `chmod +x setup_grok_env.sh && ./setup_grok_env.sh`
> 2. `.venv_rknn/bin/python convert_rknn.py --target rk3566 --also-pose-fp16`
> 完成后把终端里的模拟器精度对比结果发给我，并把 `rknn_output/` 目录里的 `.rknn` 文件和 `conversion_report.json` 发回给我下载。

## 2. 手动执行命令

```bash
unzip rknn_convert_bundle.zip
cd rknn_convert_bundle
chmod +x setup_grok_env.sh
./setup_grok_env.sh

# 默认：phone_v1 (INT8) + yolo11n-pose (INT8) + 额外产出一份 yolo11n-pose FP16 备选
.venv_rknn/bin/python convert_rknn.py --target rk3566 --also-pose-fp16
```

## 3. 产物说明（全部在 `rknn_output/`）

- `phone_v1_rk3566_i8.rknn`：主模型（每帧常驻 NPU 推理）
- `yolo11n_pose_rk3566_i8.rknn`：按需触发姿态模型（INT8）
- `yolo11n_pose_rk3566_fp16.rknn`：姿态模型 FP16 备选（若模拟器显示 INT8 关键点误差偏大，可直接改用它）
- `conversion_report.json`：模拟器精度与掉点对比报告

## 4. 量化掉点排查

- 若 `phone_v1` INT8 掉点偏多，可重跑尝试 `mmse` 校准算法：
  ```bash
  .venv_rknn/bin/python convert_rknn.py --target rk3566 --quant-algo mmse --also-pose-fp16
  ```
- 若 `pose` INT8 关键点误差 > 8 px，泰山派上优先部署 `yolo11n_pose_rk3566_fp16.rknn`（仅检出手机帧触发，耗时仍可控）。
"""
    (bundle_dir / 'GROK_CONVERT_README.md').write_text(text, encoding='utf-8')


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--output', type=Path, default=ROOT / 'transfer' / 'rknn_convert_bundle')
    parser.add_argument('--opset', type=int, default=12)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--skip-verify', action='store_true')
    args = parser.parse_args()

    bundle_dir = args.output.resolve()
    zip_path = bundle_dir.with_suffix('.zip')
    if bundle_dir.exists():
        shutil.rmtree(bundle_dir)
    if zip_path.exists():
        zip_path.unlink()

    models_dir = bundle_dir / 'models'
    models_dir.mkdir(parents=True, exist_ok=True)

    imgsz = current_config.imgsz()
    conf_thr = current_config.scenario_c_confidence()
    nms_iou = current_config.nms_iou()
    pose_conf_thr = 0.25
    phone_pt = current_config.scenario_c_phone_weights(verify=True)
    pose_pt = current_config.scenario_c_pose_weights(verify=True)
    ds_root = registry.path(current_config.scenario_c()['dataset'])

    phone_onnx = models_dir / 'phone_v1_rknn.onnx'
    pose_onnx = models_dir / 'yolo11n_pose_rknn.onnx'

    print(f'[1/5] Exporting ONNX (opset={args.opset}) -> {models_dir}', flush=True)
    phone_meta = export_split_onnx(phone_pt, phone_onnx, task='detect', imgsz=imgsz, opset=args.opset)
    pose_meta = export_split_onnx(pose_pt, pose_onnx, task='pose', imgsz=imgsz, opset=args.opset)

    eq_report = None
    if not args.skip_verify:
        print('[2/5] Verifying ONNX equivalence vs PyTorch .pt...', flush=True)
        eq_report = verify_onnx_equivalence(
            phone_pt_path=phone_pt,
            pose_pt_path=pose_pt,
            phone_onnx_path=phone_onnx,
            pose_onnx_path=pose_onnx,
            conf_thr=conf_thr,
            pose_conf_thr=pose_conf_thr,
            nms_iou=nms_iou,
            imgsz=imgsz,
        )
        print(
            f"      Equivalence PASS: phone_box<={eq_report['max_phone_box_diff_px']}px, "
            f"phone_conf<={eq_report['max_phone_conf_diff']}, "
            f"kpt<={eq_report['max_kpt_coord_diff_px']}px, "
            f"Scenario C={eq_report['scenario_c_agreement']}",
            flush=True,
        )

    print('[3/5] Sampling calibration & val_smoke sets with anti-leakage check...', flush=True)
    calib_phone, calib_pose, val_smoke = _select_calibration_and_smoke(ds_root, seed=args.seed)
    protected = _load_protected_hashes()
    selected_hashes = {r['image_sha256'] for r in calib_phone + calib_pose + val_smoke}
    for name, prot_hashes in protected.items():
        overlap = selected_hashes & prot_hashes
        if overlap:
            raise RuntimeError(f'ANTI-LEAKAGE FAILURE: {len(overlap)} images overlap with {name}!')
    print(f'      Anti-leakage PASS: 0 overlap with mdad_test (440) and statefarm_eval (452)', flush=True)

    _write_letterboxed_calib(calib_phone, ds_root, bundle_dir, 'calib_phone', 'calib_phone.txt', imgsz=imgsz)
    _write_letterboxed_calib(calib_pose, ds_root, bundle_dir, 'calib_pose', 'calib_pose.txt', imgsz=imgsz)

    print('[4/5] Writing val_smoke reference outputs & standalone scripts...', flush=True)
    _build_val_smoke_and_ref(
        val_smoke, ds_root, bundle_dir, phone_onnx, pose_onnx,
        conf_thr=conf_thr, pose_conf_thr=pose_conf_thr, nms_iou=nms_iou, imgsz=imgsz,
    )

    shutil.copyfile(HERE / 'convert_rknn.py', bundle_dir / 'convert_rknn.py')
    shutil.copyfile(HERE / 'setup_grok_env.sh', bundle_dir / 'setup_grok_env.sh')
    (bundle_dir / 'setup_grok_env.sh').chmod(0o755)
    shutil.copyfile(HERE / 'rknn_postprocess.py', bundle_dir / 'rknn_postprocess.py')
    shutil.copyfile(BASE / 'core' / 'scenario_c.py', bundle_dir / 'scenario_c.py')

    meta = {
        'phone_pt_sha256': current_config.sha256(phone_pt),
        'pose_pt_sha256': current_config.sha256(pose_pt),
        'phone_onnx_sha256': digest(phone_onnx),
        'pose_onnx_sha256': digest(pose_onnx),
        'imgsz': imgsz,
        'conf_thr': conf_thr,
        'pose_conf_thr': pose_conf_thr,
        'nms_iou': nms_iou,
        'opset': args.opset,
        'calib_phone_count': len(calib_phone),
        'calib_pose_count': len(calib_pose),
        'val_smoke_count': len(val_smoke),
        'anti_leakage_overlap': {'mdad_test': 0, 'statefarm_eval': 0},
        'equivalence': eq_report,
        'phone_onnx_meta': phone_meta,
        'pose_onnx_meta': pose_meta,
    }
    write_json(bundle_dir / 'bundle_meta.json', meta)
    _write_grok_readme(bundle_dir, meta)

    print(f'[5/5] Creating zip archive -> {zip_path}', flush=True)
    with zipfile.ZipFile(zip_path, 'w', compression=zipfile.ZIP_DEFLATED) as zf:
        for file_path in sorted(bundle_dir.rglob('*')):
            if file_path.is_file():
                arcname = Path(bundle_dir.name) / file_path.relative_to(bundle_dir)
                zf.write(file_path, arcname)

    with zipfile.ZipFile(zip_path, 'r') as zf:
        bad = zf.testzip()
        if bad is not None:
            raise RuntimeError(f'Corrupt zip entry: {bad}')

    size_mb = zip_path.stat().st_size / (1024 * 1024)
    print(f'Bundle ready: {bundle_dir} ({size_mb:.2f} MB zip: {zip_path})', flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
