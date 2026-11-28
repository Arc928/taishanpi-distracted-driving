#!/usr/bin/env python3
"""Evaluate phone_det_v1 on its fixed 554-image val split and select operating threshold strictly on val.

Read-only wrt all datasets; never touches test/eval splits.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps
from ultralytics import YOLO
from ultralytics.utils.metrics import ap_per_class

EXP_DIR = Path(__file__).resolve().parent
YOLO_PHONE_DIR = EXP_DIR.parents[1]
REPO_ROOT = YOLO_PHONE_DIR.parent
if str(YOLO_PHONE_DIR) not in sys.path:
    sys.path.insert(0, str(YOLO_PHONE_DIR))

from core.io import csv_rows, digest, write_json  # noqa: E402
from core.registry import path as dataset_path  # noqa: E402
from core.scenario_c import phone_class_id  # noqa: E402

IOUV = np.linspace(0.50, 0.95, 10)


def load_val_rows() -> tuple[Path, list[dict]]:
    root = dataset_path('phone_det_v1')
    rows = [r for r in csv_rows(root / 'manifest.csv') if r['split'] == 'val']
    if len(rows) != 554:
        raise ValueError(f'Expected 554 val rows in phone_det_v1, got {len(rows)}')
    for r in rows:
        img_path = (root / r['image']).resolve()
        lbl_path = root / r['label']
        with Image.open(img_path) as im:
            im_t = ImageOps.exif_transpose(im)
            w, h = im_t.size
        scale = 640.0 / max(w, h)
        gt_boxes = []
        gt_buckets = []
        text = lbl_path.read_text(encoding='utf-8').strip()
        if text:
            for line in text.splitlines():
                parts = line.split()
                cls_id = int(parts[0])
                if cls_id != 0:
                    raise ValueError(f'Unexpected class id {cls_id} in {lbl_path}')
                xc, yc, bw, bh = map(float, parts[1:])
                x1 = (xc - 0.5 * bw) * w
                y1 = (yc - 0.5 * bh) * h
                x2 = (xc + 0.5 * bw) * w
                y2 = (yc + 0.5 * bh) * h
                gt_boxes.append([x1, y1, x2, y2])
                area_640 = (bw * w * scale) * (bh * h * scale)
                if area_640 < 1024.0:
                    gt_buckets.append('small')
                elif area_640 < 9216.0:
                    gt_buckets.append('medium')
                else:
                    gt_buckets.append('large')
        r['abs_image'] = str(img_path)
        r['width'] = w
        r['height'] = h
        r['gt_boxes'] = np.asarray(gt_boxes, dtype=np.float64) if gt_boxes else np.zeros((0, 4), dtype=np.float64)
        r['gt_buckets'] = gt_buckets
        r['is_positive'] = len(gt_boxes) > 0
    return root, rows


def box_iou_matrix(gt: np.ndarray, pred: np.ndarray) -> np.ndarray:
    """Pairwise IoU matrix of shape (M, N) between gt (M, 4) and pred (N, 4)."""
    if len(gt) == 0 or len(pred) == 0:
        return np.zeros((len(gt), len(pred)), dtype=np.float64)
    x1 = np.maximum(gt[:, None, 0], pred[None, :, 0])
    y1 = np.maximum(gt[:, None, 1], pred[None, :, 1])
    x2 = np.minimum(gt[:, None, 2], pred[None, :, 2])
    y2 = np.minimum(gt[:, None, 3], pred[None, :, 3])
    inter = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
    area_g = np.maximum(0.0, gt[:, 2] - gt[:, 0]) * np.maximum(0.0, gt[:, 3] - gt[:, 1])
    area_p = np.maximum(0.0, pred[:, 2] - pred[:, 0]) * np.maximum(0.0, pred[:, 3] - pred[:, 1])
    union = area_g[:, None] + area_p[None, :] - inter
    return np.where(union > 0.0, inter / union, 0.0)


def greedy_match(iou: np.ndarray, thresholds: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Ultralytics-style IoU-sorted greedy 1-to-1 matching.

    Returns:
        tp_det: (N, T) bool array for detections
        gt_matched: (M, T) bool array for GT boxes
    """
    m, n = iou.shape
    t = len(thresholds)
    tp_det = np.zeros((n, t), dtype=bool)
    gt_matched = np.zeros((m, t), dtype=bool)
    if m == 0 or n == 0:
        return tp_det, gt_matched
    for k, thr in enumerate(thresholds):
        gi, di = np.nonzero(iou >= thr)
        if gi.size == 0:
            continue
        pairs = np.stack([gi, di], axis=1)
        if pairs.shape[0] > 1:
            scores = iou[pairs[:, 0], pairs[:, 1]]
            pairs = pairs[np.argsort(-scores, kind='mergesort')]
            _, det_first = np.unique(pairs[:, 1], return_index=True)
            pairs = pairs[np.sort(det_first)]
            _, gt_first = np.unique(pairs[:, 0], return_index=True)
            pairs = pairs[np.sort(gt_first)]
        tp_det[pairs[:, 1], k] = True
        gt_matched[pairs[:, 0], k] = True
    return tp_det, gt_matched


def predict_batch(model: YOLO, rows: list[dict], conf: float, iou_nms: float, batch_size: int = 16) -> dict[str, list[dict]]:
    cls_id = phone_class_id(model)
    out: dict[str, list[dict]] = {}
    for start in range(0, len(rows), batch_size):
        batch = rows[start:start + batch_size]
        results = model.predict(
            [r['abs_image'] for r in batch],
            imgsz=640,
            conf=conf,
            iou=iou_nms,
            classes=[cls_id],
            device='mps',
            verbose=False,
        )
        for r, res in zip(batch, results):
            dets = [
                {'confidence': float(s), 'xyxy': b}
                for b, s in zip(res.boxes.xyxy.cpu().tolist(), res.boxes.conf.cpu().tolist())
            ]
            dets.sort(key=lambda d: d['confidence'], reverse=True)
            out[r['id']] = dets
    return out


def compute_subset_metrics(rows: list[dict], preds_by_id: dict[str, list[dict]]) -> dict:
    all_tp = []
    all_conf = []
    all_target = []
    bucket_totals = {'small': 0, 'medium': 0, 'large': 0}
    bucket_hits_025 = {'small': 0, 'medium': 0, 'large': 0}
    total_pos_boxes = 0
    matched_pos_boxes_025 = 0
    neg_imgs = 0
    neg_fp_imgs_025 = 0
    pos_imgs = 0
    pos_hit_imgs_025 = 0

    for r in rows:
        gt = r['gt_boxes']
        dets = preds_by_id[r['id']]
        pred_boxes = np.asarray([d['xyxy'] for d in dets], dtype=np.float64) if dets else np.zeros((0, 4), dtype=np.float64)
        pred_conf = np.asarray([d['confidence'] for d in dets], dtype=np.float64) if dets else np.zeros((0,), dtype=np.float64)

        if len(gt) > 0:
            all_target.append(np.zeros((len(gt),), dtype=np.int64))
            total_pos_boxes += len(gt)
            pos_imgs += 1
            for bkt in r['gt_buckets']:
                bucket_totals[bkt] += 1

        if len(pred_boxes) > 0:
            iou_all = box_iou_matrix(gt, pred_boxes)
            tp_det, _ = greedy_match(iou_all, IOUV)
            all_tp.append(tp_det)
            all_conf.append(pred_conf)
        else:
            all_tp.append(np.zeros((0, len(IOUV)), dtype=bool))
            all_conf.append(np.zeros((0,), dtype=np.float64))

        dets_025 = [d for d in dets if d['confidence'] >= 0.25]
        if len(gt) > 0:
            if dets_025:
                p025 = np.asarray([d['xyxy'] for d in dets_025], dtype=np.float64)
                iou025 = box_iou_matrix(gt, p025)
                _, gt_m025 = greedy_match(iou025, np.array([0.50]))
                hits = gt_m025[:, 0]
                matched_pos_boxes_025 += int(hits.sum())
                if hits.any():
                    pos_hit_imgs_025 += 1
                for idx, hit in enumerate(hits):
                    if hit:
                        bucket_hits_025[r['gt_buckets'][idx]] += 1
        else:
            neg_imgs += 1
            if dets_025:
                neg_fp_imgs_025 += 1

    tp_cat = np.concatenate(all_tp, axis=0) if all_tp else np.zeros((0, len(IOUV)), dtype=bool)
    conf_cat = np.concatenate(all_conf, axis=0) if all_conf else np.zeros((0,), dtype=np.float64)
    target_cat = np.concatenate(all_target, axis=0) if all_target else np.zeros((0,), dtype=np.int64)
    pred_cls_cat = np.zeros((len(conf_cat),), dtype=np.int64)

    if len(conf_cat) > 0 and len(target_cat) > 0:
        _, _, p, r_val, f1, ap, _, _, _, f1_curve, x, _ = ap_per_class(
            tp_cat, conf_cat, pred_cls_cat, target_cat, plot=False, names={0: 'phone'}
        )
        best_idx = int(np.argmax(f1_curve[0]))
        map50 = float(ap[0, 0])
        map50_95 = float(ap[0].mean())
        max_f1 = float(f1[0])
        conf_at_max_f1 = float(x[best_idx])
    else:
        map50 = map50_95 = max_f1 = conf_at_max_f1 = 0.0

    return {
        'images': len(rows),
        'pos_images': pos_imgs,
        'neg_images': neg_imgs,
        'gt_boxes': total_pos_boxes,
        'mAP50': round(map50, 4),
        'mAP50_95': round(map50_95, 4),
        'maxF1': round(max_f1, 4),
        'conf_at_maxF1': round(conf_at_max_f1, 3),
        'box_recall_at_025': round(matched_pos_boxes_025 / total_pos_boxes, 4) if total_pos_boxes else 0.0,
        'box_hits_at_025': matched_pos_boxes_025,
        'pos_img_hits_at_025': pos_hit_imgs_025,
        'neg_fp_imgs_at_025': neg_fp_imgs_025,
        'buckets_at_025': {
            k: {'hit': bucket_hits_025[k], 'total': bucket_totals[k]}
            for k in ('small', 'medium', 'large')
        },
    }


def evaluate_threshold_sweep(rows: list[dict], preds_by_id: dict[str, list[dict]]) -> tuple[list[dict], float]:
    sweep_thrs = [round(0.15 + 0.05 * i, 2) for i in range(10)]  # 0.15 .. 0.60
    results = []

    for thr in sweep_thrs:
        coco_pos_total = coco_pos_hit = 0
        mdad_pos_total = mdad_pos_hit = 0
        mdad_front_total = mdad_front_hit = 0
        mdad_side_total = mdad_side_hit = 0
        coco_neg_total = coco_neg_fp = 0
        mdad_bg_total = mdad_bg_fp = 0
        tp_boxes = fp_boxes = fn_boxes = 0

        for r in rows:
            dets = [d for d in preds_by_id[r['id']] if d['confidence'] >= thr]
            gt = r['gt_boxes']
            if len(gt) > 0:
                if dets:
                    p = np.asarray([d['xyxy'] for d in dets], dtype=np.float64)
                    iou = box_iou_matrix(gt, p)
                    tp_det, gt_m = greedy_match(iou, np.array([0.50]))
                    tp_c = int(tp_det[:, 0].sum())
                    fp_c = len(dets) - tp_c
                    fn_c = len(gt) - int(gt_m[:, 0].sum())
                    img_hit = bool((iou >= 0.50).any())
                else:
                    tp_c = 0
                    fp_c = 0
                    fn_c = len(gt)
                    img_hit = False
                tp_boxes += tp_c
                fp_boxes += fp_c
                fn_boxes += fn_c

                if r['source'] == 'coco_phone':
                    coco_pos_total += 1
                    coco_pos_hit += int(img_hit)
                elif r['source'] == '3mdad':
                    mdad_pos_total += 1
                    mdad_pos_hit += int(img_hit)
                    if r['view'] == 'front':
                        mdad_front_total += 1
                        mdad_front_hit += int(img_hit)
                    elif r['view'] == 'side':
                        mdad_side_total += 1
                        mdad_side_hit += int(img_hit)
            else:
                fp_boxes += len(dets)
                has_fp = len(dets) > 0
                if r['source'] == 'coco_phone':
                    coco_neg_total += 1
                    coco_neg_fp += int(has_fp)
                elif r['source'] == '3mdad':
                    mdad_bg_total += 1
                    mdad_bg_fp += int(has_fp)

        total_pos_hit = coco_pos_hit + mdad_pos_hit
        total_pos = coco_pos_total + mdad_pos_total
        total_bg_fp = coco_neg_fp + mdad_bg_fp
        total_neg = coco_neg_total + mdad_bg_total
        p_box = tp_boxes / (tp_boxes + fp_boxes) if (tp_boxes + fp_boxes) else 0.0
        r_box = tp_boxes / (tp_boxes + fn_boxes) if (tp_boxes + fn_boxes) else 0.0
        f1_box = (2 * p_box * r_box / (p_box + r_box)) if (p_box + r_box) else 0.0

        results.append({
            'threshold': thr,
            'coco_pos_hit': coco_pos_hit,
            'coco_pos_total': coco_pos_total,
            'mdad_pos_hit': mdad_pos_hit,
            'mdad_pos_total': mdad_pos_total,
            'mdad_front_hit': mdad_front_hit,
            'mdad_front_total': mdad_front_total,
            'mdad_side_hit': mdad_side_hit,
            'mdad_side_total': mdad_side_total,
            'total_pos_hit': total_pos_hit,
            'total_pos': total_pos,
            'coco_neg_fp': coco_neg_fp,
            'coco_neg_total': coco_neg_total,
            'mdad_bg_fp': mdad_bg_fp,
            'mdad_bg_total': mdad_bg_total,
            'total_bg_fp': total_bg_fp,
            'total_neg': total_neg,
            'score': total_pos_hit - total_bg_fp,
            'box_precision': round(p_box, 4),
            'box_recall': round(r_box, 4),
            'box_f1': round(f1_box, 4),
        })

    # Fixed pre-committed rule over [0.20 .. 0.60]: max (total_pos_hit - total_bg_fp), ties broken by higher threshold.
    candidates = [row for row in results if 0.20 <= row['threshold'] <= 0.60]
    best = max(candidates, key=lambda row: (row['score'], row['threshold']))
    return results, float(best['threshold'])


def main():
    root, rows = load_val_rows()

    v1_best = YOLO_PHONE_DIR / 'runs/phone_det_v1_20261127_yolo11n/weights/best.pt'
    v1_last = YOLO_PHONE_DIR / 'runs/phone_det_v1_20261127_yolo11n/weights/last.pt'
    v0_best = YOLO_PHONE_DIR / 'runs/phone_det_v0_20261126_yolo11n/weights/best.pt'
    off_11n = REPO_ROOT / 'yolo11n.pt'
    off_11s = YOLO_PHONE_DIR / 'experiments/prototype_scenario_c_20261119/yolo11s.pt'

    models = [
        ('official_11n', off_11n),
        ('phone_v0_e75', v0_best),
        ('phone_v1_e74', v1_best),
        ('phone_v1_e80', v1_last),
        ('official_11s', off_11s),
    ]

    print('=== Step 3a: Ultralytics rectangular val check for phone_v1_e74 ===')
    m_v1 = YOLO(str(v1_best))
    rect_metrics = m_v1.val(
        data=str(root / 'data.yaml'),
        imgsz=640,
        device='mps',
        plots=False,
        save=False,
        project='/tmp/phone_det_v1_rect_val',
        name='e74',
        exist_ok=True,
        verbose=False,
    )
    rect_summary = {
        'precision': round(float(rect_metrics.box.mp), 5),
        'recall': round(float(rect_metrics.box.mr), 5),
        'mAP50': round(float(rect_metrics.box.map50), 5),
        'mAP50_95': round(float(rect_metrics.box.map), 5),
    }
    print('  rect val:', rect_summary)

    print('\n=== Step 3b: Same-protocol square-640 predict (conf=0.001, iou=0.70) on 554 val images ===')
    subsets = {
        'overall': rows,
        'coco': [r for r in rows if r['source'] == 'coco_phone'],
        'mdad_incar': [r for r in rows if r['source'] == '3mdad'],
        'mdad_incar_front': [r for r in rows if r['source'] == '3mdad' and r['view'] == 'front'],
        'mdad_incar_side': [r for r in rows if r['source'] == '3mdad' and r['view'] == 'side'],
    }

    comparison = {}
    for tag, wpath in models:
        print(f'  Evaluating {tag} ({wpath.name}) ...')
        model = m_v1 if tag == 'phone_v1_e74' else YOLO(str(wpath))
        preds = predict_batch(model, rows, conf=0.001, iou_nms=0.70)
        per_subset = {sname: compute_subset_metrics(srows, preds) for sname, srows in subsets.items()}
        comparison[tag] = {
            'weights': str(wpath),
            'sha256': digest(wpath),
            'subsets': per_subset,
        }
        ov = per_subset['overall']
        cc = per_subset['coco']
        md = per_subset['mdad_incar']
        mf = per_subset['mdad_incar_front']
        ms = per_subset['mdad_incar_side']
        print(
            f"    overall: mAP50={ov['mAP50']:.4f} mAP50-95={ov['mAP50_95']:.4f} maxF1={ov['maxF1']:.4f}@{ov['conf_at_maxF1']:.3f} "
            f"boxR@0.25={ov['box_hits_at_025']}/{ov['gt_boxes']} bgFP@0.25={ov['neg_fp_imgs_at_025']}/{ov['neg_images']}"
        )
        print(
            f"    coco   : mAP50={cc['mAP50']:.4f} boxR@0.25={cc['box_hits_at_025']}/{cc['gt_boxes']} "
            f"S/M/L={cc['buckets_at_025']['small']['hit']}/{cc['buckets_at_025']['small']['total']},"
            f"{cc['buckets_at_025']['medium']['hit']}/{cc['buckets_at_025']['medium']['total']},"
            f"{cc['buckets_at_025']['large']['hit']}/{cc['buckets_at_025']['large']['total']} "
            f"hardNegFP={cc['neg_fp_imgs_at_025']}/{cc['neg_images']}"
        )
        print(
            f"    3mdad  : mAP50={md['mAP50']:.4f} mAP50-95={md['mAP50_95']:.4f} "
            f"posImg@0.25={md['pos_img_hits_at_025']}/{md['pos_images']} "
            f"(front {mf['pos_img_hits_at_025']}/{mf['pos_images']}, side {ms['pos_img_hits_at_025']}/{ms['pos_images']}) "
            f"bgFP={md['neg_fp_imgs_at_025']}/{md['neg_images']}"
        )

    print('\n=== Step 3c: Threshold sweep for phone_v1_e74 (imgsz=640, conf>=0.10, iou=0.50) ===')
    sweep_preds = predict_batch(m_v1, rows, conf=0.10, iou_nms=0.50)
    sweep_table, selected_conf = evaluate_threshold_sweep(rows, sweep_preds)
    for row in sweep_table:
        mark = ' <-- SELECTED' if row['threshold'] == selected_conf else ''
        print(
            f"  thr={row['threshold']:.2f} | score={row['score']:3d} | "
            f"pos={row['total_pos_hit']}/{row['total_pos']} "
            f"(coco {row['coco_pos_hit']}/{row['coco_pos_total']}, "
            f"mdad {row['mdad_pos_hit']}/{row['mdad_pos_total']} "
            f"[F:{row['mdad_front_hit']}/{row['mdad_front_total']} S:{row['mdad_side_hit']}/{row['mdad_side_total']}]) | "
            f"bgFP={row['total_bg_fp']}/{row['total_neg']} "
            f"(coco {row['coco_neg_fp']}/{row['coco_neg_total']}, mdad {row['mdad_bg_fp']}/{row['mdad_bg_total']}) | "
            f"boxF1={row['box_f1']:.4f}{mark}"
        )

    out_payload = {
        'dataset': 'phone_det_v1',
        'dataset_manifest_sha256': digest(root / 'manifest.csv'),
        'val_images': len(rows),
        'ultralytics_rect_val': rect_summary,
        'same_protocol_predict': {'imgsz': 640, 'conf': 0.001, 'iou': 0.70, 'models': comparison},
        'threshold_selection': {
            'weights': str(v1_best),
            'weights_sha256': digest(v1_best),
            'predict_protocol': {'imgsz': 640, 'conf': 0.10, 'iou': 0.50},
            'rule': 'Maximize score = total_pos_hit - total_bg_fp over [0.20..0.60] step 0.05; ties broken by higher threshold.',
            'selected_confidence': selected_conf,
            'sweep': sweep_table,
        },
    }
    out_path = EXP_DIR / 'val_eval.json'
    write_json(out_path, out_payload)
    print(f'\nSaved val evaluation to {out_path}')
    print(f'SELECTED_CONFIDENCE={selected_conf:.2f}')


if __name__ == '__main__':
    main()
