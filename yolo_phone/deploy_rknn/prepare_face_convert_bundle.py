#!/usr/bin/env python3
"""Build a self-contained Linux x86_64 Grok Bot RKNN conversion bundle for Phase 4A face DMS models.

Includes:
  - RetinaFace_mobile320.onnx + static-batch 2d106det_static.onnx (verified against 2d106det.onnx)
  - 100 3MDAD train frontal 320x320 calibration JPEGs for RetinaFace
  - 100 3MDAD train frontal 192x192 aligned face crops for 2d106det
  - 20 3MDAD val frontal smoke images + Mac FP32 ONNX reference outputs
  - Anti-leakage SHA-256 verification against 3MDAD test (440) and State Farm eval (452)
  - Standalone convert_face_rknn.py + setup_grok_env.sh + GROK_FACE_CONVERT_README.md

Output:
  transfer/rknn_face_convert_bundle/ and transfer/rknn_face_convert_bundle.zip
"""
from __future__ import annotations

import argparse
import json
import random
import shutil
import sys
import zipfile
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import onnx
import onnxruntime as ort

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
ROOT = BASE.parent
if str(BASE) not in sys.path:
    sys.path.insert(0, str(BASE))

from core import config as current_config  # noqa: E402
from core import registry  # noqa: E402
from core.face_metrics import extract_face_metrics  # noqa: E402
from core.io import csv_rows, digest, write_json  # noqa: E402
from core.sources import localize  # noqa: E402
from deploy_rknn.face_postprocess import (  # noqa: E402
    LANDMARK_SIZE,
    RETINAFACE_SIZE,
    decode_landmark106_outputs,
    decode_retinaface_outputs,
    pick_primary_face,
    prepare_landmark_crop,
    prepare_landmark_onnx,
    prepare_retinaface_onnx,
)
from deploy_rknn.rknn_postprocess import letterbox_bgr  # noqa: E402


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


def _export_static_landmark_onnx(src_onnx: Path, dst_onnx: Path, sample_bgr: np.ndarray | None = None) -> float:
    model = onnx.load(str(src_onnx))
    dim0 = model.graph.input[0].type.tensor_type.shape.dim[0]
    dim0.ClearField('dim_param')
    dim0.dim_value = 1
    onnx.checker.check_model(model)
    onnx.save(model, str(dst_onnx))

    sess_orig = ort.InferenceSession(str(src_onnx), providers=['CPUExecutionProvider'])
    sess_stat = ort.InferenceSession(str(dst_onnx), providers=['CPUExecutionProvider'])
    in_name = sess_orig.get_inputs()[0].name
    if sample_bgr is None:
        tensor = np.full((1, 3, LANDMARK_SIZE, LANDMARK_SIZE), 128.0, dtype=np.float32)
    else:
        crop, _, _ = prepare_landmark_crop(sample_bgr, [180.0, 100.0, 420.0, 360.0])
        tensor = prepare_landmark_onnx(crop)
    out_orig = sess_orig.run(None, {in_name: tensor})[0]
    out_stat = sess_stat.run(None, {in_name: tensor})[0]
    max_diff = float(np.max(np.abs(out_orig - out_stat)))
    if max_diff >= 1e-6:
        raise RuntimeError(f'Static 2d106det ONNX output diverged by {max_diff} >= 1e-6')
    return max_diff


def _stratified_sample(rows: list[dict], count: int, seed: int) -> list[dict]:
    by_action: dict[str, list[dict]] = defaultdict(list)
    for r in sorted(rows, key=lambda item: item['id']):
        by_action[r['source_action']].append(r)
    rng = random.Random(seed)
    for bucket in by_action.values():
        rng.shuffle(bucket)
    actions = sorted(by_action.keys())
    selected: list[dict] = []
    idx = 0
    while len(selected) < count:
        progressed = False
        for act in actions:
            bucket = by_action[act]
            if idx < len(bucket):
                selected.append(bucket[idx])
                progressed = True
                if len(selected) >= count:
                    break
        if not progressed:
            break
        idx += 1
    if len(selected) < count:
        raise ValueError(f'Need {count} samples, got {len(selected)}')
    return selected


def _write_grok_face_readme(bundle_dir: Path, meta: dict) -> None:
    text = f"""# 泰山派 RK3566 Phase 4A 人脸模型 RKNN 转换包 (Grok Bot)

本压缩包由 `yolo_phone/deploy_rknn/prepare_face_convert_bundle.py` 生成，无 PyTorch 依赖，可直接在 Linux `x86_64` 云主机运行。

## 包含内容
- `models/RetinaFace_mobile320.onnx` (`sha256`: `{meta['retinaface_onnx_sha256'][:16]}...`)
- `models/2d106det_static.onnx` (`[1, 3, 192, 192]`, 与原动态模型误差 `{meta['static_landmark_max_diff']:.2e}`)
- `calib_retinaface/`（{meta['calib_retinaface_count']} 张 320×320 车内前向训练图）与 `calib_landmark/`（{meta['calib_landmark_count']} 张 192×192 人脸裁剪）
- `val_smoke_face/`（{meta['val_smoke_count']} 张 3MDAD `val` 前向验收图）与 `val_smoke_face_ref.json`（Mac FP32 参考基准）
- 防泄漏校验：`mdad_test` (440) 与 `statefarm_eval` (452) 重合均为 `0`

## 执行步骤

```bash
unzip rknn_face_convert_bundle.zip
cd rknn_face_convert_bundle
chmod +x setup_grok_env.sh
./setup_grok_env.sh

.venv_rknn/bin/python convert_face_rknn.py --target rk3566
```

## 产物（位于 `rknn_face_output/`）
- **推荐默认组合**：
  - `retinaface_mobile320_rk3566_i8.rknn`（INT8，约 ~1.6 MB）
  - `landmark_2d106_rk3566_fp16.rknn`（FP16 坐标回归，避免 INT8 关键点抖动）
- 备选：`retinaface_mobile320_rk3566_fp16.rknn`、`landmark_2d106_rk3566_i8.rknn`
- 精度对比报告：`conversion_report.json`
"""
    (bundle_dir / 'GROK_FACE_CONVERT_README.md').write_text(text, encoding='utf-8')


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--output', type=Path, default=ROOT / 'transfer' / 'rknn_face_convert_bundle')
    parser.add_argument('--calib-count', type=int, default=100)
    parser.add_argument('--smoke-count', type=int, default=20)
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()

    bundle_dir = args.output.resolve()
    zip_path = bundle_dir.with_suffix('.zip')
    if bundle_dir.exists():
        shutil.rmtree(bundle_dir)
    if zip_path.exists():
        zip_path.unlink()

    models_dir = bundle_dir / 'models'
    models_dir.mkdir(parents=True, exist_ok=True)

    rf_src = current_config.face_dms_det_onnx(verify=True)
    lmk_src = current_config.face_dms_lmk_onnx(verify=True)
    face_conf = current_config.face_dms_conf()
    face_iou = 0.40

    rf_dst = models_dir / 'RetinaFace_mobile320.onnx'
    lmk_dst = models_dir / '2d106det_static.onnx'
    shutil.copyfile(rf_src, rf_dst)

    print('[1/5] Sampling 3MDAD frontal train/val sets with anti-leakage check...', flush=True)
    mdad_rows = csv_rows(registry.path('mdad_selection_v1') / 'manifest.csv')
    train_front = [r for r in mdad_rows if r['split'] == 'train' and r['view'] == 'front']
    val_front = [r for r in mdad_rows if r['split'] == 'val' and r['view'] == 'front']

    # Sample extra train candidates in case RetinaFace misses a few occluded frames when cropping calib_landmark
    train_pool = _stratified_sample(train_front, min(len(train_front), args.calib_count + 40), seed=args.seed)
    val_smoke = _stratified_sample(val_front, args.smoke_count, seed=args.seed + 100)

    protected = _load_protected_hashes()
    selected_hashes = {r['image_sha256'] for r in train_pool + val_smoke}
    for name, prot_hashes in protected.items():
        overlap = selected_hashes & prot_hashes
        if overlap:
            raise RuntimeError(f'ANTI-LEAKAGE FAILURE: {len(overlap)} images overlap with {name}!')
    print('      Anti-leakage PASS: 0 overlap with mdad_test (440) and statefarm_eval (452)', flush=True)

    # Verify static 2d106det ONNX using a real localized frontal frame
    first_src = Path(localize(train_pool[0]['source_image']))
    sample_bgr = cv2.imread(str(first_src))
    print('[2/5] Exporting static [1,3,192,192] 2d106det_static.onnx & verifying diff...', flush=True)
    max_static_diff = _export_static_landmark_onnx(lmk_src, lmk_dst, sample_bgr=sample_bgr)
    print(f'      Static ONNX equivalence PASS (max_diff={max_static_diff:.2e})', flush=True)

    rf_sess = ort.InferenceSession(str(rf_dst), providers=['CPUExecutionProvider'])
    lmk_sess = ort.InferenceSession(str(lmk_dst), providers=['CPUExecutionProvider'])
    rf_in = rf_sess.get_inputs()[0].name
    lmk_in = lmk_sess.get_inputs()[0].name

    print(f'[3/5] Building {args.calib_count} RetinaFace & Landmark calibration crops...', flush=True)
    rf_calib_dir = bundle_dir / 'calib_retinaface'
    lmk_calib_dir = bundle_dir / 'calib_landmark'
    rf_calib_dir.mkdir(parents=True, exist_ok=True)
    lmk_calib_dir.mkdir(parents=True, exist_ok=True)

    rf_rels: list[str] = []
    lmk_rels: list[str] = []
    used_hashes: set[str] = set()
    for r in train_pool:
        src = Path(localize(r['source_image']))
        if digest(src) != r['image_sha256']:
            raise ValueError(f'SHA-256 mismatch for {r["id"]}')
        bgr = cv2.imread(str(src))
        if bgr is None:
            raise ValueError(f'Cannot read {src}')
        if len(rf_rels) < args.calib_count:
            lb, _ = letterbox_bgr(bgr, imgsz=RETINAFACE_SIZE)
            rel_rf = f'calib_retinaface/{r["id"]}.jpg'
            if not cv2.imwrite(str(bundle_dir / rel_rf), lb, [int(cv2.IMWRITE_JPEG_QUALITY), 95]):
                raise RuntimeError(f'Failed writing {rel_rf}')
            rf_rels.append(rel_rf)
            used_hashes.add(r['image_sha256'])

        if len(lmk_rels) < args.calib_count:
            rf_t, rf_meta = prepare_retinaface_onnx(bgr)
            faces = decode_retinaface_outputs(rf_sess.run(None, {rf_in: rf_t}), rf_meta, conf_thr=face_conf, nms_iou=face_iou)
            face = pick_primary_face(faces)
            if face is not None:
                crop_bgr, _, _ = prepare_landmark_crop(bgr, face['xyxy'])
                rel_lmk = f'calib_landmark/{r["id"]}.jpg'
                if not cv2.imwrite(str(bundle_dir / rel_lmk), crop_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 95]):
                    raise RuntimeError(f'Failed writing {rel_lmk}')
                lmk_rels.append(rel_lmk)
                used_hashes.add(r['image_sha256'])

        if len(rf_rels) >= args.calib_count and len(lmk_rels) >= args.calib_count:
            break

    if len(rf_rels) < args.calib_count or len(lmk_rels) < args.calib_count:
        raise RuntimeError(f'Insufficient calibration samples: rf={len(rf_rels)}, lmk={len(lmk_rels)}')

    (bundle_dir / 'calib_retinaface.txt').write_text('\n'.join(rf_rels) + '\n', encoding='utf-8')
    (bundle_dir / 'calib_landmark.txt').write_text('\n'.join(lmk_rels) + '\n', encoding='utf-8')

    print(f'[4/5] Writing {len(val_smoke)} val_smoke_face FP32 references & standalone scripts...', flush=True)
    smoke_dir = bundle_dir / 'val_smoke_face'
    smoke_dir.mkdir(parents=True, exist_ok=True)
    smoke_items: list[dict] = []
    for r in val_smoke:
        src = Path(localize(r['source_image']))
        if digest(src) != r['image_sha256']:
            raise ValueError(f'SHA-256 mismatch for smoke image {r["id"]}')
        dst = smoke_dir / f'{r["id"]}.jpg'
        shutil.copyfile(src, dst)
        bgr = cv2.imread(str(dst))
        h, w = bgr.shape[:2]
        rf_t, rf_meta = prepare_retinaface_onnx(bgr)
        faces = decode_retinaface_outputs(rf_sess.run(None, {rf_in: rf_t}), rf_meta, conf_thr=face_conf, nms_iou=face_iou)
        face = pick_primary_face(faces)
        entry = {
            'id': r['id'],
            'action': r['source_action'],
            'image': f'val_smoke_face/{dst.name}',
            'image_sha256': r['image_sha256'],
            'face_box': None,
            'confidence': None,
            'lmk106': None,
            'ear': None,
            'mar': None,
            'yaw_deg': None,
            'pitch_deg': None,
            'pose_ok': None,
        }
        if face is not None:
            crop_bgr, _, IM = prepare_landmark_crop(bgr, face['xyxy'])
            lmk_outs = lmk_sess.run(None, {lmk_in: prepare_landmark_onnx(crop_bgr)})
            lmk106 = decode_landmark106_outputs(lmk_outs, IM)
            metrics = extract_face_metrics(face['xyxy'], lmk106, img_w=w, img_h=h, conf=face['confidence'])
            entry.update({
                'face_box': [round(float(v), 3) for v in face['xyxy']],
                'confidence': round(float(face['confidence']), 5),
                'lmk106': [[round(float(p[0]), 2), round(float(p[1]), 2)] for p in lmk106.tolist()],
                'ear': metrics['ear'],
                'mar': metrics['mar'],
                'yaw_deg': metrics['yaw_deg'],
                'pitch_deg': metrics['pitch_deg'],
                'pose_ok': metrics['pose_ok'],
            })
        smoke_items.append(entry)

    write_json(
        bundle_dir / 'val_smoke_face_ref.json',
        {
            'face_conf': face_conf,
            'face_nms_iou': face_iou,
            'items': smoke_items,
        },
    )

    shutil.copyfile(HERE / 'convert_face_rknn.py', bundle_dir / 'convert_face_rknn.py')
    shutil.copyfile(HERE / 'setup_grok_env.sh', bundle_dir / 'setup_grok_env.sh')
    (bundle_dir / 'setup_grok_env.sh').chmod(0o755)
    shutil.copyfile(HERE / 'rknn_postprocess.py', bundle_dir / 'rknn_postprocess.py')
    shutil.copyfile(HERE / 'face_postprocess.py', bundle_dir / 'face_postprocess.py')
    shutil.copyfile(BASE / 'core' / 'face_metrics.py', bundle_dir / 'face_metrics.py')

    meta = {
        'retinaface_onnx_sha256': digest(rf_dst),
        'landmark_static_onnx_sha256': digest(lmk_dst),
        'static_landmark_max_diff': max_static_diff,
        'face_conf': face_conf,
        'face_nms_iou': face_iou,
        'calib_retinaface_count': len(rf_rels),
        'calib_landmark_count': len(lmk_rels),
        'val_smoke_count': len(smoke_items),
        'val_smoke_faces_detected': sum(1 for it in smoke_items if it['face_box'] is not None),
        'anti_leakage_overlap': {'mdad_test': 0, 'statefarm_eval': 0},
    }
    write_json(bundle_dir / 'bundle_meta.json', meta)
    _write_grok_face_readme(bundle_dir, meta)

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
    print(f'Face conversion bundle ready: {bundle_dir} ({size_mb:.2f} MB zip: {zip_path})', flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
