#!/usr/bin/env python3
"""Zero-cost prototype verification for Scenario C (generic phone + pose geometry)
versus the current active end-to-end YOLO11n model.

Read-only with respect to all datasets and active configs.
Supports:
  - eval (default): run quantitative + visual comparison across:
      1) External out-of-domain dataset (non-State-Farm images from
         Multi-Class Driver Behavior Image Dataset)
      2) 3MDAD human-reviewed test split (440 images)
      3) State Farm independent 3-driver eval split (452 images)
  - demo: run side-by-side comparison on custom images/folder or webcam.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import time
from collections import Counter
from pathlib import Path

import cv2
from PIL import Image, ImageDraw, ImageOps
from ultralytics import YOLO

YOLO_PHONE_DIR = Path(__file__).resolve().parents[2]
REPO_ROOT = YOLO_PHONE_DIR.parent
if str(YOLO_PHONE_DIR) not in sys.path:
    sys.path.insert(0, str(YOLO_PHONE_DIR))

from core import config as current_config
from core.io import csv_rows, digest, write_csv, write_json
from core.labels import NAMES, json_to_yolo
from core.metrics import categorize, ground_truth
from core.registry import path as dataset_path
from core.scenario_c import (
    CELL_PHONE_COCO_ID,
    KP_HEAD,
    KP_SHOULDERS,
    KP_WRISTS,
    boxes_overlap,
    classify_phones_with_pose,
    expand_box,
    extract_primary_person,
    phone_class_id,
    point_to_box_dist,
)
from core.sources import root as resolve_root

PROTO_DIR = Path(__file__).resolve().parent
EXTERNAL_ROOT = Path('/Users/arc928/Downloads/Multi-Class Driver Behavior Image Dataset')


def load_external_non_sf() -> list[dict]:
    """Load non-State-Farm images from Multi-Class Driver Behavior Image Dataset (verified by SHA-256)."""
    sf_root = resolve_root('statefarm') / 'imgs' / 'train'
    sf_by_size: dict[int, list[Path]] = {}
    for p in sf_root.rglob('*.jpg'):
        sf_by_size.setdefault(p.stat().st_size, []).append(p)
    sf_hash_cache: dict[Path, str] = {}

    folder_map = {
        'texting_phone': ('positive', 'texting'),
        'talking_phone': ('positive', 'calling'),
        'safe_driving': ('background', 'background'),
        'other_activities': ('background', 'background'),
        'turning': ('background', 'background'),
    }

    rows = []
    for folder, (cat, gt_class) in folder_map.items():
        d = EXTERNAL_ROOT / folder
        if not d.is_dir():
            continue
        for p in sorted(d.iterdir()):
            if not p.is_file() or p.name.startswith('.'):
                continue
            sz = p.stat().st_size
            is_sf = False
            if sz in sf_by_size:
                h = hashlib.sha256(p.read_bytes()).hexdigest()
                for sp in sf_by_size[sz]:
                    if sp not in sf_hash_cache:
                        sf_hash_cache[sp] = hashlib.sha256(sp.read_bytes()).hexdigest()
                    if sf_hash_cache[sp] == h:
                        is_sf = True
                        break
            if is_sf:
                continue
            with Image.open(p) as im:
                im_t = ImageOps.exif_transpose(im)
                w, h_px = im_t.size
            subdomain = 'dashcam_683x384' if (w, h_px) == (683, 384) else 'smartphone_photo'
            rows.append({
                'id': f'{folder}/{p.name}',
                'path': str(p),
                'category': cat,
                'gt_class': gt_class,
                'sub_group': folder,
                'subdomain': subdomain,
                'width': w,
                'height': h_px,
            })
    return rows


def load_3mdad_test() -> list[dict]:
    """Load the human-reviewed 3MDAD test split (440 images), read-only."""
    review = dataset_path('mdad_review_v1')
    baseline_dir = dataset_path('mdad_test_review_baseline')
    excluded = {e['id']: e['reason'] for e in csv_rows(baseline_dir / 'exclusions.csv')}
    rows = []
    for r in csv_rows(review / 'manifest.csv'):
        if r['source'] != '3mdad' or r['split'] != 'test':
            continue
        jp = review / r['annotation_json']
        gt = ground_truth(json_to_yolo(jp))
        cat = categorize(r, gt, excluded)
        classes = sorted({NAMES[c] for c, _ in gt})
        gt_cls = classes[0] if len(classes) == 1 else ('mixed' if classes else 'background')
        rows.append({
            'id': r['id'],
            'path': str((review / r['image']).resolve()),
            'category': cat,
            'gt_class': gt_cls,
            'sub_group': r['view'],
            'subdomain': r['view'],
            'source_action': r['source_action'],
        })
    return rows


def load_statefarm_eval() -> list[dict]:
    """Load the independent 3-driver State Farm eval split (452 images), read-only."""
    root = dataset_path('statefarm_base_1of8')
    rows = []
    for r in csv_rows(root / 'manifest.csv'):
        if r['split'] != 'val':
            continue
        cat = 'background' if r['class_name'] == 'background' else 'positive'
        rows.append({
            'id': Path(r['image']).stem,
            'path': str((root / r['image']).resolve()),
            'category': cat,
            'gt_class': r['class_name'],
            'sub_group': r['subject'],
            'subdomain': r['subject'],
        })
    return rows


def predict_e2e_batch(model: YOLO, rows: list[dict], batch_size: int = 16) -> dict[str, list[dict]]:
    out = {}
    for start in range(0, len(rows), batch_size):
        batch = rows[start:start + batch_size]
        results = model.predict(
            [r['path'] for r in batch],
            imgsz=640,
            conf=0.10,
            iou=0.50,
            device='mps',
            verbose=False,
        )
        for r, res in zip(batch, results):
            out[r['id']] = [
                {'class_id': int(c), 'class_name': NAMES[int(c)], 'confidence': float(s), 'xyxy': b}
                for b, s, c in zip(
                    res.boxes.xyxy.cpu().tolist(),
                    res.boxes.conf.cpu().tolist(),
                    res.boxes.cls.cpu().tolist(),
                )
            ]
    return out


def predict_phone_batch(model: YOLO, rows: list[dict], batch_size: int = 16) -> dict[str, list[dict]]:
    cls_id = phone_class_id(model)
    out = {}
    for start in range(0, len(rows), batch_size):
        batch = rows[start:start + batch_size]
        results = model.predict(
            [r['path'] for r in batch],
            imgsz=640,
            conf=0.10,
            iou=0.50,
            classes=[cls_id],
            device='mps',
            verbose=False,
        )
        for r, res in zip(batch, results):
            out[r['id']] = [
                {'confidence': float(s), 'xyxy': b}
                for b, s in zip(
                    res.boxes.xyxy.cpu().tolist(),
                    res.boxes.conf.cpu().tolist(),
                )
            ]
    return out


predict_coco_phone_batch = predict_phone_batch


def predict_pose_batch(model: YOLO, rows: list[dict], batch_size: int = 16) -> dict[str, dict | None]:
    out = {}
    for start in range(0, len(rows), batch_size):
        batch = rows[start:start + batch_size]
        results = model.predict(
            [r['path'] for r in batch],
            imgsz=640,
            conf=0.25,
            iou=0.50,
            device='mps',
            verbose=False,
        )
        for r, res in zip(batch, results):
            out[r['id']] = extract_primary_person(res)
    return out


def summarize_behavior(rows: list[dict], dets_by_id: dict[str, list[dict]], raw_phone_counts: dict[str, int] | None = None) -> dict:
    """Compute image-level behavior summary + diagnostic decomposition."""
    stats = {
        'texting': {'total': 0, 'hit': 0, 'wrong_class_only': 0, 'missed': 0, 'any_phone': 0},
        'calling': {'total': 0, 'hit': 0, 'wrong_class_only': 0, 'missed': 0, 'any_phone': 0},
        'background': {'total': 0, 'fp': 0, 'fp_texting': 0, 'fp_calling': 0, 'raw_phone_any': 0},
        'not_visible': {'total': 0, 'fired': 0},
    }
    for r in rows:
        dets = dets_by_id[r['id']]
        pred_classes = {d['class_name'] for d in dets}
        has_raw = (raw_phone_counts[r['id']] > 0) if raw_phone_counts is not None else (len(dets) > 0)

        if r['category'] == 'positive' and r['gt_class'] in ('texting', 'calling'):
            g = r['gt_class']
            s = stats[g]
            s['total'] += 1
            if has_raw:
                s['any_phone'] += 1
            if g in pred_classes:
                s['hit'] += 1
            elif pred_classes:
                s['wrong_class_only'] += 1
            else:
                s['missed'] += 1
        elif r['category'] == 'background':
            s = stats['background']
            s['total'] += 1
            if has_raw:
                s['raw_phone_any'] += 1
            if pred_classes:
                s['fp'] += 1
                if 'texting' in pred_classes:
                    s['fp_texting'] += 1
                if 'calling' in pred_classes:
                    s['fp_calling'] += 1
        elif r['category'] == 'not_visible':
            stats['not_visible']['total'] += 1
            if pred_classes:
                stats['not_visible']['fired'] += 1

    # Conditional rule accuracy on positives where Scenario C emitted a driver phone
    pos_with_det = (
        stats['texting']['hit'] + stats['texting']['wrong_class_only']
        + stats['calling']['hit'] + stats['calling']['wrong_class_only']
    )
    pos_right = stats['texting']['hit'] + stats['calling']['hit']
    stats['rule_accuracy_given_det'] = round(pos_right / pos_with_det, 4) if pos_with_det else None
    return stats


def evaluate_e2e_at(rows: list[dict], raw_preds: dict[str, list[dict]], thr: float) -> dict:
    dets = {r['id']: [b for b in raw_preds[r['id']] if b['confidence'] >= thr] for r in rows}
    overall = summarize_behavior(rows, dets)
    by_sub = {}
    for sub in sorted({r['subdomain'] for r in rows}):
        sub_rows = [r for r in rows if r['subdomain'] == sub]
        by_sub[sub] = summarize_behavior(sub_rows, dets)
    return {'overall': overall, 'by_subdomain': by_sub, 'dets': dets}


def evaluate_scenario_c_at(
    rows: list[dict],
    phone_preds: dict[str, list[dict]],
    pose_preds: dict[str, dict | None],
    thr: float,
    require_wrist: bool = False,
) -> dict:
    dets = {}
    raw_counts = {}
    person_hits = 0
    for r in rows:
        res = classify_phones_with_pose(phone_preds[r['id']], pose_preds[r['id']], thr, require_wrist=require_wrist)
        dets[r['id']] = res['detections']
        raw_counts[r['id']] = res['raw_phone_count']
        if res['person_detected']:
            person_hits += 1
    overall = summarize_behavior(rows, dets, raw_counts)
    overall['person_detected_rate'] = round(person_hits / len(rows), 4) if rows else 0.0
    by_sub = {}
    for sub in sorted({r['subdomain'] for r in rows}):
        sub_rows = [r for r in rows if r['subdomain'] == sub]
        by_sub[sub] = summarize_behavior(sub_rows, dets, raw_counts)
    return {'overall': overall, 'by_subdomain': by_sub, 'dets': dets}


def draw_panel(path: str, e2e_dets: list[dict], c_dets: list[dict], person: dict | None, title: str, w: int = 380, h: int = 285) -> Image.Image:
    im = ImageOps.exif_transpose(Image.open(path)).convert('RGB')
    ow, oh = im.size
    scale = min(w / ow, h / oh)
    nw, nh = int(round(ow * scale)), int(round(oh * scale))
    im_r = im.resize((nw, nh))
    canvas = Image.new('RGB', (w, h + 32), (24, 24, 24))
    ox, oy = (w - nw) // 2, 32 + (h - nh) // 2
    canvas.paste(im_r, (ox, oy))
    draw = ImageDraw.Draw(canvas)

    def map_box(b):
        return [ox + b[0] * scale, oy + b[1] * scale, ox + b[2] * scale, oy + b[3] * scale]

    if person is not None:
        hb = map_box(person['head_box'])
        draw.rectangle(hb, outline=(120, 200, 255), width=1)
        for pt in person['head_pts'].values():
            px, py = ox + pt[0] * scale, oy + pt[1] * scale
            draw.ellipse([px - 2, py - 2, px + 2, py + 2], fill=(120, 200, 255))
        for pt in person['wrist_pts'].values():
            px, py = ox + pt[0] * scale, oy + pt[1] * scale
            draw.ellipse([px - 3, py - 3, px + 3, py + 3], fill=(255, 220, 0))

    # Draw e78 boxes in orange/red dashed-like thin border
    for d in e2e_dets:
        mb = map_box(d['xyxy'])
        draw.rectangle(mb, outline=(255, 90, 60), width=2)
        draw.text((mb[0] + 2, max(32, mb[1] - 12)), f"e78:{d['class_name']} {d['confidence']:.2f}", fill=(255, 120, 90))

    # Draw Scenario C boxes in bright green
    for d in c_dets:
        mb = map_box(d['xyxy'])
        draw.rectangle(mb, outline=(60, 240, 120), width=3)
        draw.text((mb[0] + 2, min(h + 18, mb[3] + 2)), f"C:{d['class_name']} {d['confidence']:.2f}", fill=(80, 255, 140))

    draw.text((6, 4), title[:58], fill=(245, 245, 245))
    draw.text((6, 17), 'RED=e78@0.20  GREEN=C(11n+pose@0.25)  BLUE=head  YEL=wrist', fill=(190, 190, 190))
    return canvas


def save_contact_sheet(items: list[tuple[dict, list[dict], list[dict], dict | None]], out_path: Path, max_items: int = 16):
    if not items:
        return
    chosen = items[:max_items]
    cols = 4
    pw, ph = 380, 317
    rows_n = math.ceil(len(chosen) / cols)
    sheet = Image.new('RGB', (cols * pw, rows_n * ph), (16, 16, 16))
    for i, (r, e2e_d, c_d, person) in enumerate(chosen):
        title = f"{r['gt_class']} | {r['id']}"
        panel = draw_panel(r['path'], e2e_d, c_d, person, title)
        sheet.paste(panel, ((i % cols) * pw, (i // cols) * ph))
    sheet.save(out_path, quality=88)


def fmt_stats(s: dict) -> str:
    t, c, bg, nv = s['texting'], s['calling'], s['background'], s['not_visible']
    parts = [
        f"texting={t['hit']}/{t['total']}(phone={t['any_phone']},wrong={t['wrong_class_only']})",
        f"calling={c['hit']}/{c['total']}(phone={c['any_phone']},wrong={c['wrong_class_only']})",
        f"bg_FP={bg['fp']}/{bg['total']}",
    ]
    if nv['total']:
        parts.append(f"not_vis={nv['fired']}/{nv['total']}")
    if s.get('rule_accuracy_given_det') is not None:
        parts.append(f"rule_acc={s['rule_accuracy_given_det']*100:.1f}%")
    return ' | '.join(parts)


def parse_phone_models(specs: list[str]) -> list[tuple[str, Path]]:
    parsed: list[tuple[str, Path]] = []
    seen_tags: set[str] = set()
    for spec in specs:
        if '=' not in spec:
            raise ValueError(f'--phone-model 格式必须为 <tag>=<path>: {spec!r}')
        tag, raw_path = spec.split('=', 1)
        tag = tag.strip()
        if not tag or tag in seen_tags:
            raise ValueError(f'--phone-model 标签无效或重复: {tag!r}')
        p = Path(raw_path).expanduser().resolve()
        if not p.is_file():
            raise FileNotFoundError(f'权重文件不存在: {p}')
        seen_tags.add(tag)
        parsed.append((tag, p))
    return parsed


def run_eval(out_dir: Path, phone_model_specs: list[str] | None = None, eval_conf: float | None = None):
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    custom_specs = parse_phone_models(phone_model_specs or [])
    e78_weights = current_config.weights_path(verify=True)
    e78_model = YOLO(str(e78_weights))
    coco_11n = YOLO(str(REPO_ROOT / 'yolo11n.pt'))
    coco_11s = YOLO(str(PROTO_DIR / 'yolo11s.pt')) if not custom_specs else None
    pose_11n = YOLO(str(PROTO_DIR / 'yolo11n-pose.pt'))
    custom_models = [(tag, path, digest(path), YOLO(str(path))) for tag, path in custom_specs]

    benchmarks = {
        'external_non_sf': load_external_non_sf(),
        'mdad_test': load_3mdad_test(),
        'statefarm_eval': load_statefarm_eval(),
    }

    report = {
        'meta': {
            'e78_weights': str(e78_weights),
            'e78_sha256': digest(e78_weights),
            'e78_active_conf': current_config.confidence(),
            'scenario_c_default_conf': 0.25,
            **({'eval_conf': float(eval_conf)} if eval_conf is not None else {}),
            'custom_phone_models': [
                {'tag': tag, 'path': str(path), 'sha256': sha}
                for tag, path, sha, _ in custom_models
            ],
            'note': 'A-priori geometric rule; no tuning on test sets.',
        },
        'benchmarks': {},
    }

    for bname, rows in benchmarks.items():
        print(f'\n=== Running benchmark: {bname} ({len(rows)} images) ===')
        t_b = time.time()
        e78_raw = predict_e2e_batch(e78_model, rows)
        ph11n_raw = predict_phone_batch(coco_11n, rows)
        ph11s_raw = predict_phone_batch(coco_11s, rows) if coco_11s is not None else None
        pose_raw = predict_pose_batch(pose_11n, rows)

        e78_020 = evaluate_e2e_at(rows, e78_raw, 0.20)
        e78_050 = evaluate_e2e_at(rows, e78_raw, 0.50)

        c11n_grid = {str(thr): evaluate_scenario_c_at(rows, ph11n_raw, pose_raw, thr) for thr in (0.15, 0.20, 0.25, 0.35, 0.50)}
        c11n_wrist = evaluate_scenario_c_at(rows, ph11n_raw, pose_raw, 0.25, require_wrist=True)
        c11s_025 = evaluate_scenario_c_at(rows, ph11s_raw, pose_raw, 0.25) if ph11s_raw is not None else None
        c11s_015 = evaluate_scenario_c_at(rows, ph11s_raw, pose_raw, 0.15) if ph11s_raw is not None else None

        print(f"  e78 @0.20 (online): {fmt_stats(e78_020['overall'])}")
        print(f"  e78 @0.50         : {fmt_stats(e78_050['overall'])}")
        print(f"  C 11n+pose @0.25  : {fmt_stats(c11n_grid['0.25']['overall'])} (person={c11n_grid['0.25']['overall']['person_detected_rate']*100:.1f}%)")
        print(f"  C 11n+pose @0.15  : {fmt_stats(c11n_grid['0.15']['overall'])}")
        print(f"  C 11n+wrist @0.25 : {fmt_stats(c11n_wrist['overall'])}")
        if c11s_025 is not None:
            print(f"  C 11s+pose @0.25  : {fmt_stats(c11s_025['overall'])}")
            print(f"  C 11s+pose @0.15  : {fmt_stats(c11s_015['overall'])}")

        for sub in sorted(e78_020['by_subdomain']):
            print(f"    [{sub}] e78@0.20 : {fmt_stats(e78_020['by_subdomain'][sub])}")
            print(f"    [{sub}] C11n@0.25: {fmt_stats(c11n_grid['0.25']['by_subdomain'][sub])}")
            if c11s_025 is not None:
                print(f"    [{sub}] C11s@0.25: {fmt_stats(c11s_025['by_subdomain'][sub])}")

        # Background breakdown by folder for external dataset
        bg_by_folder = {}
        if bname == 'external_non_sf':
            for folder in ('safe_driving', 'other_activities', 'turning'):
                f_rows = [r for r in rows if r['sub_group'] == folder]
                bg_by_folder[folder] = {
                    'total': len(f_rows),
                    'e78_020_fp': sum(bool(e78_020['dets'][r['id']]) for r in f_rows),
                    'c11n_025_fp': sum(bool(c11n_grid['0.25']['dets'][r['id']]) for r in f_rows),
                    'c11s_025_fp': sum(bool(c11s_025['dets'][r['id']]) for r in f_rows) if c11s_025 is not None else None,
                }
            print('  External background FP by folder:', bg_by_folder)

        # Save visual contact sheets for quick human inspection
        c_wins, e78_wins, c_fps, c_misses = [], [], [], []
        for r in rows:
            ed = e78_020['dets'][r['id']]
            cd = c11n_grid['0.25']['dets'][r['id']]
            p = pose_raw[r['id']]
            if r['category'] == 'positive':
                e_hit = any(d['class_name'] == r['gt_class'] for d in ed)
                c_hit = any(d['class_name'] == r['gt_class'] for d in cd)
                if c_hit and not e_hit:
                    c_wins.append((r, ed, cd, p))
                elif e_hit and not c_hit:
                    e78_wins.append((r, ed, cd, p))
                if not c_hit:
                    c_misses.append((r, ed, cd, p))
            elif r['category'] == 'background' and cd:
                c_fps.append((r, ed, cd, p))

        save_contact_sheet(c_wins, out_dir / f'{bname}_c11n_wins.jpg')
        save_contact_sheet(e78_wins, out_dir / f'{bname}_e78_wins.jpg')
        save_contact_sheet(c_fps, out_dir / f'{bname}_c11n_fp.jpg')
        if bname == 'mdad_test':
            save_contact_sheet(c_misses, out_dir / f'{bname}_c11n_misses.jpg')

        # Strip per-image dets before JSON serialization
        def clean(d):
            return {'overall': d['overall'], 'by_subdomain': d['by_subdomain']}

        custom_results = {}
        custom_thrs = tuple(sorted({0.15, 0.20, 0.25, 0.35, 0.50} | ({float(eval_conf)} if eval_conf is not None else set())))
        eval_key = str(float(eval_conf)) if eval_conf is not None else None
        sheet_key = eval_key if eval_key is not None else '0.25'
        for tag, _, _, c_model in custom_models:
            raw_pred = predict_phone_batch(c_model, rows)
            grid = {str(thr): evaluate_scenario_c_at(rows, raw_pred, pose_raw, thr) for thr in custom_thrs}
            wrist = evaluate_scenario_c_at(rows, raw_pred, pose_raw, 0.25, require_wrist=True)
            wrist_eval = (
                evaluate_scenario_c_at(rows, raw_pred, pose_raw, float(eval_conf), require_wrist=True)
                if eval_conf is not None
                else None
            )
            if eval_key is not None and eval_key not in ('0.25', '0.15'):
                print(f"  C {tag}+pose @{eval_key} : {fmt_stats(grid[eval_key]['overall'])}")
            print(f"  C {tag}+pose @0.25  : {fmt_stats(grid['0.25']['overall'])}")
            print(f"  C {tag}+pose @0.15  : {fmt_stats(grid['0.15']['overall'])}")
            print(f"  C {tag}+wrist @0.25 : {fmt_stats(wrist['overall'])}")
            if wrist_eval is not None and eval_key != '0.25':
                print(f"  C {tag}+wrist @{eval_key}: {fmt_stats(wrist_eval['overall'])}")
            for sub in sorted(e78_020['by_subdomain']):
                if eval_key is not None and eval_key != '0.25':
                    print(f"    [{sub}] {tag}@{eval_key}: {fmt_stats(grid[eval_key]['by_subdomain'][sub])}")
                print(f"    [{sub}] {tag}@0.25: {fmt_stats(grid['0.25']['by_subdomain'][sub])}")

            t_wins, t_e78_wins, t_fps, t_misses = [], [], [], []
            miss_rows = []
            for r in rows:
                ed = e78_020['dets'][r['id']]
                td = grid[sheet_key]['dets'][r['id']]
                p = pose_raw[r['id']]
                if r['category'] == 'positive':
                    e_hit = any(d['class_name'] == r['gt_class'] for d in ed)
                    t_hit = any(d['class_name'] == r['gt_class'] for d in td)
                    if t_hit and not e_hit:
                        t_wins.append((r, ed, td, p))
                    elif e_hit and not t_hit:
                        t_e78_wins.append((r, ed, td, p))
                    if not t_hit:
                        t_misses.append((r, ed, td, p))
                        max_raw = max((x['confidence'] for x in raw_pred[r['id']]), default=0.0)
                        miss_rows.append({
                            'id': r['id'],
                            'subdomain': r['subdomain'],
                            'gt_class': r['gt_class'],
                            'source_action': r.get('source_action', ''),
                            'max_phone_conf': round(max_raw, 4),
                            'e78_hit': e_hit,
                            'path': r['path'],
                        })
                elif r['category'] == 'background' and td:
                    t_fps.append((r, ed, td, p))

            save_contact_sheet(t_wins, out_dir / f'{bname}_{tag}_wins.jpg')
            save_contact_sheet(t_e78_wins, out_dir / f'{bname}_{tag}_e78_wins.jpg')
            save_contact_sheet(t_fps, out_dir / f'{bname}_{tag}_fp.jpg')
            if bname == 'mdad_test':
                save_contact_sheet(t_misses, out_dir / f'{bname}_{tag}_misses.jpg')
                write_csv(out_dir / f'{bname}_{tag}_misses.csv', miss_rows)

            custom_results[tag] = {
                'grid': {k: clean(v) for k, v in grid.items()},
                'wrist_025': clean(wrist),
                **({'eval_conf': float(eval_conf), 'wrist_at_eval_conf': clean(wrist_eval)} if wrist_eval is not None else {}),
                'disagreement_counts': {
                    f'{tag}_wins_on_pos': len(t_wins),
                    'e78_wins_on_pos': len(t_e78_wins),
                    f'{tag}_bg_fp': len(t_fps),
                    'misses': len(t_misses),
                },
            }

        report['benchmarks'][bname] = {
            'total_images': len(rows),
            'elapsed_sec': round(time.time() - t_b, 2),
            'e78_020': clean(e78_020),
            'e78_050': clean(e78_050),
            'c_yolo11n_pose': {k: clean(v) for k, v in c11n_grid.items()},
            'c_yolo11n_pose_wrist_025': clean(c11n_wrist),
            'c_yolo11s_pose_025': clean(c11s_025) if c11s_025 is not None else None,
            'c_yolo11s_pose_015': clean(c11s_015) if c11s_015 is not None else None,
            'custom_phone_models': custom_results,
            'bg_by_folder': bg_by_folder,
            'disagreement_counts': {
                'c11n_wins_on_pos': len(c_wins),
                'e78_wins_on_pos': len(e78_wins),
                'c11n_bg_fp': len(c_fps),
            },
        }

    report['meta']['total_elapsed_sec'] = round(time.time() - t0, 2)
    write_json(out_dir / 'report.json', report)
    print(f'\nDone in {report["meta"]["total_elapsed_sec"]}s. Saved to {out_dir}')


def run_demo_images(paths: list[Path], out_dir: Path, phone_conf: float = 0.25, phone_model_specs: list[str] | None = None):
    out_dir.mkdir(parents=True, exist_ok=True)
    e78_model = YOLO(str(current_config.weights_path(verify=True)))
    custom_specs = parse_phone_models(phone_model_specs or [])
    phone_path = custom_specs[0][1] if custom_specs else (REPO_ROOT / 'yolo11n.pt')
    phone_model = YOLO(str(phone_path))
    cls_id = phone_class_id(phone_model)
    pose_11n = YOLO(str(PROTO_DIR / 'yolo11n-pose.pt'))

    files = []
    for p in paths:
        if p.is_dir():
            for ext in ('*.jpg', '*.jpeg', '*.png', '*.JPG', '*.PNG'):
                files.extend(sorted(p.glob(ext)))
        elif p.is_file():
            files.append(p)
    if not files:
        raise SystemExit('未找到图片文件')

    for f in files:
        e_res = e78_model.predict(str(f), imgsz=640, conf=current_config.confidence(), iou=0.5, device='mps', verbose=False)[0]
        e_dets = [
            {'class_id': int(c), 'class_name': NAMES[int(c)], 'confidence': float(s), 'xyxy': b}
            for b, s, c in zip(e_res.boxes.xyxy.cpu().tolist(), e_res.boxes.conf.cpu().tolist(), e_res.boxes.cls.cpu().tolist())
        ]
        p_res = phone_model.predict(str(f), imgsz=640, conf=phone_conf, iou=0.5, classes=[cls_id], device='mps', verbose=False)[0]
        ph_boxes = [{'confidence': float(s), 'xyxy': b} for b, s in zip(p_res.boxes.xyxy.cpu().tolist(), p_res.boxes.conf.cpu().tolist())]
        pose_res = pose_11n.predict(str(f), imgsz=640, conf=0.25, iou=0.5, device='mps', verbose=False)[0]
        person = extract_primary_person(pose_res)
        c_out = classify_phones_with_pose(ph_boxes, person, phone_conf)

        panel = draw_panel(str(f), e_dets, c_out['detections'], person, f.name, w=720, h=540)
        out_file = out_dir / f'{f.stem}_compare.jpg'
        panel.save(out_file, quality=92)
        print(f'{f.name}: e78={[(d["class_name"], round(d["confidence"], 2)) for d in e_dets]} | '
              f'C={[(d["class_name"], round(d["confidence"], 2)) for d in c_out["detections"]]} -> {out_file}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode', choices=('eval', 'demo'), default='eval')
    parser.add_argument('--output', type=Path, default=PROTO_DIR / 'results')
    parser.add_argument('--images', nargs='+', type=Path, default=[], help='For --mode demo: image file(s) or folder(s)')
    parser.add_argument('--phone-conf', type=float, default=0.25)
    parser.add_argument('--eval-conf', type=float, default=None, help='Val-selected threshold to include in eval grid')
    parser.add_argument('--phone-model', action='append', default=[], help='Repeatable <tag>=<path> for single-class phone weights')
    args = parser.parse_args()

    if args.mode == 'eval':
        run_eval(args.output, phone_model_specs=args.phone_model, eval_conf=args.eval_conf)
    else:
        run_demo_images(args.images, args.output, phone_conf=args.phone_conf, phone_model_specs=args.phone_model)


if __name__ == '__main__':
    main()
