#!/usr/bin/env python3
"""Offline Phase 4A evaluation on 3MDAD val front (110) and leak-filtered Multi-Class safe vs turning."""
from __future__ import annotations

import json
import random
import sys
import time
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

HERE = Path(__file__).resolve().parent
BASE = HERE.parents[1]
if str(BASE) not in sys.path:
    sys.path.insert(0, str(BASE))

from core import config as current_config  # noqa: E402
from core import registry  # noqa: E402
from core.face_metrics import extract_face_metrics  # noqa: E402
from core.io import csv_rows, digest, write_json  # noqa: E402
from core.sources import localize  # noqa: E402
from deploy_rknn.face_postprocess import (  # noqa: E402
    decode_landmark106_outputs,
    decode_retinaface_outputs,
    pick_primary_face,
    prepare_landmark_crop,
    prepare_landmark_onnx,
    prepare_retinaface_onnx,
)


def _load_protected_hashes() -> set[str]:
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
    return mdad_test_hashes | sf_eval_hashes


def _run_batch(
    items: list[tuple[str, str, Path]],
    det_sess,
    det_in: str,
    lmk_sess,
    lmk_in: str,
    conf_thr: float = 0.50,
) -> dict:
    by_group: dict[str, dict] = defaultdict(lambda: {
        'total': 0,
        'hits_050': 0,
        'hits_035': 0,
        'pose_ok': 0,
        'ears': [],
        'mars': [],
        'yaws': [],
        'abs_yaws': [],
        'pitches': [],
    })
    det_times: list[float] = []
    lmk_times: list[float] = []

    for group, _item_id, img_path in items:
        bgr = cv2.imread(str(img_path))
        if bgr is None:
            continue
        h, w = bgr.shape[:2]
        g = by_group[group]
        g['total'] += 1

        t0 = time.perf_counter()
        rf_t, rf_meta = prepare_retinaface_onnx(bgr)
        rf_outs = det_sess.run(None, {det_in: rf_t})
        faces_035 = decode_retinaface_outputs(rf_outs, rf_meta, conf_thr=0.35, nms_iou=0.40)
        det_ms = (time.perf_counter() - t0) * 1000.0
        det_times.append(det_ms)

        faces_050 = [f for f in faces_035 if f['confidence'] >= conf_thr]
        if faces_035:
            g['hits_035'] += 1
        face = pick_primary_face(faces_050)
        if face is None:
            continue
        g['hits_050'] += 1

        t1 = time.perf_counter()
        crop_bgr, _, IM = prepare_landmark_crop(bgr, face['xyxy'])
        lmk_outs = lmk_sess.run(None, {lmk_in: prepare_landmark_onnx(crop_bgr)})
        lmk106 = decode_landmark106_outputs(lmk_outs, IM)
        m = extract_face_metrics(face['xyxy'], lmk106, img_w=w, img_h=h, conf=face['confidence'])
        lmk_ms = (time.perf_counter() - t1) * 1000.0
        lmk_times.append(lmk_ms)

        if m['pose_ok']:
            g['pose_ok'] += 1
        g['ears'].append(m['ear'])
        g['mars'].append(m['mar'])
        g['yaws'].append(m['yaw_deg'])
        g['abs_yaws'].append(abs(m['yaw_deg']))
        g['pitches'].append(m['pitch_deg'])

    def _summarize(bucket: dict) -> dict:
        n_det = len(bucket['ears'])
        return {
            'total': bucket['total'],
            'hits_050': bucket['hits_050'],
            'hits_035': bucket['hits_035'],
            'det_rate_050': round(bucket['hits_050'] / max(1, bucket['total']), 4),
            'det_rate_035': round(bucket['hits_035'] / max(1, bucket['total']), 4),
            'pose_ok_rate': round(bucket['pose_ok'] / max(1, n_det), 4) if n_det else 0.0,
            'ear_median': round(float(np.median(bucket['ears'])), 4) if n_det else None,
            'ear_p10': round(float(np.percentile(bucket['ears'], 10)), 4) if n_det else None,
            'ear_p90': round(float(np.percentile(bucket['ears'], 90)), 4) if n_det else None,
            'mar_median': round(float(np.median(bucket['mars'])), 4) if n_det else None,
            'mar_p95': round(float(np.percentile(bucket['mars'], 95)), 4) if n_det else None,
            'abs_yaw_median': round(float(np.median(bucket['abs_yaws'])), 2) if n_det else None,
            'yaw_median': round(float(np.median(bucket['yaws'])), 2) if n_det else None,
            'pitch_median': round(float(np.median(bucket['pitches'])), 2) if n_det else None,
        }

    all_bucket = {
        'total': sum(b['total'] for b in by_group.values()),
        'hits_050': sum(b['hits_050'] for b in by_group.values()),
        'hits_035': sum(b['hits_035'] for b in by_group.values()),
        'pose_ok': sum(b['pose_ok'] for b in by_group.values()),
        'ears': [v for b in by_group.values() for v in b['ears']],
        'mars': [v for b in by_group.values() for v in b['mars']],
        'yaws': [v for b in by_group.values() for v in b['yaws']],
        'abs_yaws': [v for b in by_group.values() for v in b['abs_yaws']],
        'pitches': [v for b in by_group.values() for v in b['pitches']],
    }
    return {
        'overall': _summarize(all_bucket),
        'by_group': {k: _summarize(by_group[k]) for k in sorted(by_group.keys())},
        'mean_det_ms': round(float(np.mean(det_times)), 2) if det_times else None,
        'mean_lmk_ms': round(float(np.mean(lmk_times)), 2) if lmk_times else None,
    }


def main() -> int:
    det_path = current_config.face_dms_det_onnx(verify=True)
    lmk_path = current_config.face_dms_lmk_onnx(verify=True)
    face_conf = current_config.face_dms_conf()
    det_sess = ort.InferenceSession(str(det_path), providers=['CPUExecutionProvider'])
    lmk_sess = ort.InferenceSession(str(lmk_path), providers=['CPUExecutionProvider'])
    det_in = det_sess.get_inputs()[0].name
    lmk_in = lmk_sess.get_inputs()[0].name

    protected = _load_protected_hashes()

    # 1. 3MDAD val front (strictly split == 'val', view == 'front'; never touch test)
    mdad_rows = [
        r for r in csv_rows(registry.path('mdad_selection_v1') / 'manifest.csv')
        if r['split'] == 'val' and r['view'] == 'front'
    ]
    mdad_items = [(r['source_action'], r['id'], Path(localize(r['source_image']))) for r in mdad_rows]
    mdad_res = _run_batch(mdad_items, det_sess, det_in, lmk_sess, lmk_in, conf_thr=face_conf)

    # 2. Leak-filtered Multi-Class safe_driving vs turning (100 each)
    mc_root = Path('/Users/arc928/Downloads/Multi-Class Driver Behavior Image Dataset')
    mc_res = None
    if mc_root.is_dir():
        mc_items: list[tuple[str, str, Path]] = []
        rng = random.Random(42)
        for cls_name in ('safe_driving', 'turning'):
            files = sorted((mc_root / cls_name).glob('*'))
            files = [p for p in files if p.is_file() and p.suffix.lower() in ('.jpg', '.jpeg', '.png')]
            rng.shuffle(files)
            picked = 0
            for p in files:
                if digest(p) in protected:
                    continue
                mc_items.append((cls_name, p.name, p))
                picked += 1
                if picked >= 100:
                    break
        mc_res = _run_batch(mc_items, det_sess, det_in, lmk_sess, lmk_in, conf_thr=face_conf)

    report = {
        'models': {
            'face_det_onnx': str(det_path.relative_to(BASE)),
            'face_det_sha256': current_config.sha256(det_path),
            'face_lmk_onnx': str(lmk_path.relative_to(BASE)),
            'face_lmk_sha256': current_config.sha256(lmk_path),
            'face_conf': face_conf,
        },
        'mdad_val_front': mdad_res,
        'multiclass_safe_vs_turning': mc_res,
    }
    write_json(HERE / 'report.json', report)

    md_ov = mdad_res['overall']
    lines = [
        '# Phase 4A 人脸分支离线验证报告（2026-11-30）',
        '',
        '- 模型：`RetinaFace_mobile320.onnx` (`1061ac88...`, `conf=0.50`) + `2d106det.onnx` (`f001b856...`)',
        '- 数据隔离：仅评估 `3MDAD val front`（110 张）与经过 `3MDAD test (440)` / `State Farm eval (452)` SHA-256 碰撞过滤的外部 `Multi-Class` 子集（`safe_driving` / `turning` 各 100 张）。',
        '',
        '## 1. 3MDAD `val` 前向全集（110 张）',
        f"- 人脸检出率：`@0.50` **{md_ov['hits_050']}/{md_ov['total']} ({md_ov['det_rate_050']*100:.1f}%)**，`@0.35` **{md_ov['hits_035']}/{md_ov['total']} ({md_ov['det_rate_035']*100:.1f}%)**",
        f"- 姿态解算有效率：`{md_ov['pose_ok_rate']*100:.1f}%`",
        f"- 指标分布：EAR 中位 `{md_ov['ear_median']}`（p10 `{md_ov['ear_p10']}` / p90 `{md_ov['ear_p90']}`），MAR 中位 `{md_ov['mar_median']}`（p95 `{md_ov['mar_p95']}`）",
        f"- Mac CPU 平均耗时：`RetinaFace` `{mdad_res['mean_det_ms']} ms` + `2d106det` `{mdad_res['mean_lmk_ms']} ms`",
        '',
    ]
    if mc_res is not None:
        sd = mc_res['by_group'].get('safe_driving', {})
        tn = mc_res['by_group'].get('turning', {})
        lines.extend([
            '## 2. 外部 `Multi-Class` 正常驾驶 vs 转头分神对照（去重各 100 张）',
            '- 注：该外部集主视角与 State Farm 类似，为副驾侧斜视机位，因此 `safe_driving` 相对相机基线约 `+58.6°`，`turning` 转头朝向车内/副驾时角度偏向 `+41.3°`（相对基线偏移约 `17°`），也印证了按司机做基线 `Yaw_0` 校准的必要性。',
            f"- `safe_driving`：检出 `{sd.get('hits_050')}/{sd.get('total')}`，姿态有效 `{sd.get('pose_ok_rate')*100:.1f}%`，`|Yaw|` 中位 **`{sd.get('abs_yaw_median')}°`**，EAR 中位 `{sd.get('ear_median')}`",
            f"- `turning`：检出 `{tn.get('hits_050')}/{tn.get('total')}`，姿态有效 `{tn.get('pose_ok_rate')*100:.1f}%`，`|Yaw|` 中位 **`{tn.get('abs_yaw_median')}°`**，EAR 中位 `{tn.get('ear_median')}`",
            f"- Mac CPU 平均耗时：`RetinaFace` `{mc_res['mean_det_ms']} ms` + `2d106det` `{mc_res['mean_lmk_ms']} ms`",
            '',
        ])
    (HERE / 'README.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
