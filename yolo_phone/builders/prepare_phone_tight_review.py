#!/usr/bin/env python3
"""Select in-car visible positives from round4 and prefill tight phone boxes for human review.

Uses COCO yolo11s (class 67: cell phone) on full images + expanded behavior-box ROI crops
to generate candidate tight phone boxes on TRAIN images ONLY. Validation images (3MDAD val)
are sampled uniformly without reading any model scores and receive empty shapes ([]).

Read-only with respect to raw sources and existing datasets. Refuses to overwrite existing
directories, enforces full anti-leakage checks before writing to disk, and never writes data.yaml.

    ./.venv/bin/python -u yolo_phone/builders/prepare_phone_tight_review.py \
      --output yolo_phone/data/phone_tight_review_20261127
"""
from __future__ import annotations

import argparse
import json
import math
import random
import re
import sys
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

from PIL import Image, ImageOps

BASE = Path(__file__).resolve().parents[1]
if str(BASE) not in sys.path:
    sys.path.insert(0, str(BASE))

from builders.build_phone_dataset import EXTERNAL_BENCHMARK_ROOT, collect_external_non_sf_hashes
from core import registry, sources
from core.io import csv_rows, digest, write_csv, write_json
from core.labels import PHONE_NAMES, phone_json_to_yolo
from core.metrics import iou
from core.splits import EVAL_DRIVERS, check_disjoint

COCO_CELL_PHONE_ID = 67
DEFAULT_PREFILL_MODEL = BASE / 'experiments' / 'prototype_scenario_c_20261119' / 'yolo11s.pt'
MDAD_POSITIVE_ACTIONS = ('AC5', 'AC6', 'AC7', 'AC8')
SF_POSITIVE_ACTIONS = ('c1', 'c2', 'c3', 'c4')
FRAME_RE = re.compile(r'F(\d+)$')


def parse_yolo_boxes(label_path: Path, img_w: int | float, img_h: int | float) -> list[list[float]]:
    """Read YOLO normalized boxes from label_path and convert to pixel [x1, y1, x2, y2]."""
    if not label_path.is_file():
        return []
    boxes: list[list[float]] = []
    for raw in label_path.read_text(encoding='utf-8').splitlines():
        parts = raw.strip().split()
        if len(parts) != 5:
            continue
        _, xc, yc, bw, bh = map(float, parts)
        x1 = max(0.0, (xc - bw / 2.0) * img_w)
        y1 = max(0.0, (yc - bh / 2.0) * img_h)
        x2 = min(float(img_w), (xc + bw / 2.0) * img_w)
        y2 = min(float(img_h), (yc + bh / 2.0) * img_h)
        if x2 > x1 and y2 > y1:
            boxes.append([x1, y1, x2, y2])
    return boxes


def roi_crop_box(
    gt_xyxy: list[float],
    img_w: int | float,
    img_h: int | float,
    scale: float = 2.0,
    min_side: float = 180.0,
) -> tuple[int, int, int, int]:
    """Expand a behavior box around its center to form a clamped ROI crop box."""
    x1, y1, x2, y2 = gt_xyxy
    cx = 0.5 * (x1 + x2)
    cy = 0.5 * (y1 + y2)
    rw = max((x2 - x1) * scale, min_side)
    rh = max((y2 - y1) * scale, min_side)
    rx1 = max(0, int(math.floor(cx - rw / 2.0)))
    ry1 = max(0, int(math.floor(cy - rh / 2.0)))
    rx2 = min(int(img_w), int(math.ceil(cx + rw / 2.0)))
    ry2 = min(int(img_h), int(math.ceil(cy + rh / 2.0)))
    return (rx1, ry1, rx2, ry2)


def merge_phone_proposals(
    gt_boxes: list[list[float]],
    full_preds: list[dict],
    roi_preds: list[dict],
    img_w: int | float,
    img_h: int | float,
    margin: float = 12.0,
    iou_thr: float = 0.5,
) -> list[dict]:
    """Filter full-image and ROI-crop COCO phone boxes inside behavior ROIs and deduplicate via NMS."""
    if not gt_boxes:
        return []

    candidates: list[dict] = []
    for default_origin, preds in (('full', full_preds), ('roi', roi_preds)):
        for p in preds:
            bx1, by1, bx2, by2 = map(float, p['xyxy'])
            x1 = max(0.0, min(float(img_w), bx1))
            y1 = max(0.0, min(float(img_h), by1))
            x2 = max(0.0, min(float(img_w), bx2))
            y2 = max(0.0, min(float(img_h), by2))
            if (x2 - x1) < 4.0 or (y2 - y1) < 4.0:
                continue
            cx = 0.5 * (x1 + x2)
            cy = 0.5 * (y1 + y2)
            inside = any(
                (gx1 - margin) <= cx <= (gx2 + margin) and (gy1 - margin) <= cy <= (gy2 + margin)
                for gx1, gy1, gx2, gy2 in gt_boxes
            )
            if not inside:
                continue
            candidates.append({
                'xyxy': [x1, y1, x2, y2],
                'confidence': float(p['confidence']),
                'origin': p.get('origin', default_origin),
            })

    candidates.sort(key=lambda d: (-d['confidence'], d['origin'], d['xyxy']))
    kept: list[dict] = []
    for cand in candidates:
        if any(iou(cand['xyxy'], prev['xyxy']) >= iou_thr for prev in kept):
            continue
        kept.append(cand)
        if len(kept) >= len(gt_boxes):
            break
    return kept


def pick_train_cell_rows(
    rows: list[dict],
    scores_by_id: dict[str, float],
    count: int,
    seed: int,
    prefill_conf: float = 0.12,
    high_conf: float = 0.65,
) -> list[dict]:
    """Select up to `count` train candidates from one stratum, balancing prefill and hard misses."""
    if count <= 0 or not rows:
        return []

    borderline = sorted(
        (r for r in rows if prefill_conf <= scores_by_id.get(r['id'], 0.0) < high_conf),
        key=lambda r: (scores_by_id.get(r['id'], 0.0), r['id']),
    )
    missed = sorted((r for r in rows if scores_by_id.get(r['id'], 0.0) < prefill_conf), key=lambda r: r['id'])
    random.Random(seed).shuffle(missed)
    easy = sorted(
        (r for r in rows if scores_by_id.get(r['id'], 0.0) >= high_conf),
        key=lambda r: (scores_by_id.get(r['id'], 0.0), r['id']),
    )

    picks: list[dict] = []
    seen: set[str] = set()

    def take_first(pools: list[list[dict]]) -> None:
        for pool in pools:
            for item in pool:
                if item['id'] not in seen:
                    seen.add(item['id'])
                    picks.append(item)
                    return

    if count == 1:
        take_first([borderline, missed, easy])
        return picks

    # Slot 1: prefer borderline (fallback easy, then missed) so human gets useful prefill
    take_first([borderline, easy, missed])
    # Slot 2: prefer missed (fallback remaining borderline, then easy) to keep hard cases covered
    if len(picks) < count:
        take_first([missed, borderline, easy])
    # Any additional slots beyond 2
    while len(picks) < count and len(picks) < len(rows):
        before = len(picks)
        take_first([borderline, missed, easy])
        if len(picks) == before:
            break
    return picks


def _frame_sort_key(row: dict) -> tuple[int, int, str]:
    m = FRAME_RE.search(row['id'])
    if m:
        return (0, int(m.group(1)), row['id'])
    return (1, 0, row['id'])


def pick_val_cell_rows(rows: list[dict], count: int) -> list[dict]:
    """Select up to `count` val frames uniformly by temporal/id order without reading model scores."""
    if count <= 0 or not rows:
        return []
    ordered: list[dict] = []
    seen: set[str] = set()
    for r in sorted(rows, key=_frame_sort_key):
        if r['id'] not in seen:
            seen.add(r['id'])
            ordered.append(r)
    if len(ordered) <= count:
        return ordered
    picks: list[dict] = []
    picked_ids: set[str] = set()
    for i in range(count):
        idx = min(len(ordered) - 1, int((i + 0.5) * len(ordered) / count))
        cand = ordered[idx]
        if cand['id'] not in picked_ids:
            picked_ids.add(cand['id'])
            picks.append(cand)
    return picks


def load_round4_positive_pools(base_dir: Path) -> tuple[list[dict], list[dict], list[dict]]:
    """Load reviewed positive rows from round4 and verify source files exist."""
    manifest_rows = csv_rows(base_dir / 'manifest.csv')
    mdad_train: list[dict] = []
    sf_train: list[dict] = []
    mdad_val: list[dict] = []

    for r in manifest_rows:
        lbl_path = base_dir / r['label']
        if not lbl_path.is_file():
            continue
        lines = [ln.strip() for ln in lbl_path.read_text(encoding='utf-8').splitlines() if ln.strip()]
        if not lines:
            continue

        if r['source'] == '3mdad' and r['source_action'] in MDAD_POSITIVE_ACTIONS:
            if r['split'] == 'train':
                target = mdad_train
            elif r['split'] == 'val':
                target = mdad_val
            else:
                continue
        elif r['source'] == 'statefarm' and r['split'] == 'train' and r['source_action'] in SF_POSITIVE_ACTIONS:
            target = sf_train
        else:
            continue

        local_src = Path(sources.localize(r['source_image']))
        if not local_src.is_file():
            raise FileNotFoundError(f'缺失原图: {local_src} (id={r["id"]})')
        with Image.open(local_src) as im:
            w, h = ImageOps.exif_transpose(im).size
        gt_boxes = parse_yolo_boxes(lbl_path, w, h)
        if not gt_boxes:
            continue

        target.append({
            **r,
            '_local_src': local_src,
            '_img_w': w,
            '_img_h': h,
            '_gt_boxes': gt_boxes,
        })

    return mdad_train, sf_train, mdad_val


def run_coco_prefill(
    model,
    train_pool: list[dict],
    prefill_conf: float,
    batch_size: int,
) -> tuple[dict[str, list[dict]], dict[str, float]]:
    """Run COCO yolo11s on full train images + expanded behavior-box ROI crops."""
    full_by_id: dict[str, list[dict]] = {}
    for start in range(0, len(train_pool), batch_size):
        batch = train_pool[start:start + batch_size]
        imgs = [ImageOps.exif_transpose(Image.open(r['_local_src'])).convert('RGB') for r in batch]
        results = model.predict(
            imgs,
            imgsz=640,
            conf=prefill_conf,
            iou=0.5,
            classes=[COCO_CELL_PHONE_ID],
            device='mps',
            verbose=False,
        )
        for r, res in zip(batch, results):
            full_by_id[r['id']] = [
                {'xyxy': b, 'confidence': float(s), 'origin': 'full'}
                for b, s in zip(res.boxes.xyxy.cpu().tolist(), res.boxes.conf.cpu().tolist())
            ]
        if start % (batch_size * 20) == 0 or start + batch_size >= len(train_pool):
            print(f'  full prefill {min(start + batch_size, len(train_pool))}/{len(train_pool)}', flush=True)

    # Batch ROI crop inference across all behavior boxes of train_pool
    roi_tasks: list[tuple[str, tuple[int, int, int, int], Image.Image]] = []
    for r in train_pool:
        with Image.open(r['_local_src']) as im:
            rgb = ImageOps.exif_transpose(im).convert('RGB')
        for gt in r['_gt_boxes']:
            box = roi_crop_box(gt, r['_img_w'], r['_img_h'])
            if (box[2] - box[0]) >= 8 and (box[3] - box[1]) >= 8:
                roi_tasks.append((r['id'], box, rgb.crop(box)))

    roi_by_id: dict[str, list[dict]] = defaultdict(list)
    for start in range(0, len(roi_tasks), batch_size):
        batch = roi_tasks[start:start + batch_size]
        results = model.predict(
            [item[2] for item in batch],
            imgsz=640,
            conf=prefill_conf,
            iou=0.5,
            classes=[COCO_CELL_PHONE_ID],
            device='mps',
            verbose=False,
        )
        for (rec_id, (rx1, ry1, _, _), _), res in zip(batch, results):
            for b, s in zip(res.boxes.xyxy.cpu().tolist(), res.boxes.conf.cpu().tolist()):
                roi_by_id[rec_id].append({
                    'xyxy': [b[0] + rx1, b[1] + ry1, b[2] + rx1, b[3] + ry1],
                    'confidence': float(s),
                    'origin': 'roi',
                })
        if start % (batch_size * 20) == 0 or start + batch_size >= len(roi_tasks):
            print(f'  roi  prefill {min(start + batch_size, len(roi_tasks))}/{len(roi_tasks)}', flush=True)

    merged_by_id: dict[str, list[dict]] = {}
    scores_by_id: dict[str, float] = {}
    for r in train_pool:
        kept = merge_phone_proposals(
            r['_gt_boxes'],
            full_by_id.get(r['id'], []),
            roi_by_id.get(r['id'], []),
            r['_img_w'],
            r['_img_h'],
        )
        merged_by_id[r['id']] = kept
        scores_by_id[r['id']] = max((p['confidence'] for p in kept), default=0.0)
    return merged_by_id, scores_by_id


def verify_anti_leakage(selected: list[dict]) -> dict:
    """Block any driver or pixel-hash overlap with 3MDAD test, State Farm eval, or external benchmark."""
    mdad_review_rows = csv_rows(registry.path('mdad_review_v1') / 'manifest.csv')
    mdad_test_rows = [r for r in mdad_review_rows if r['source'] == '3mdad' and r['split'] == 'test']
    check_disjoint(selected + mdad_test_rows)

    mdad_test_subjects = {r['subject'] for r in mdad_test_rows}
    mdad_test_hashes = {r['image_sha256'] for r in mdad_test_rows}

    sf_base_root = registry.path('statefarm_base_1of8')
    sf_eval_rows = [r for r in csv_rows(sf_base_root / 'manifest.csv') if r['split'] == 'val']
    sf_eval_hashes = {digest(sf_base_root / r['image']) for r in sf_eval_rows}

    sf_raw_train = sources.root('statefarm').resolve() / 'imgs' / 'train'
    ext_hashes, ext_checked_count = collect_external_non_sf_hashes(EXTERNAL_BENCHMARK_ROOT, sf_raw_train)

    for rec in selected:
        if rec['source'] == 'statefarm' and rec['subject'] in EVAL_DRIVERS:
            raise ValueError(f'State Farm eval 司机泄漏: {rec["id"]}')
        if rec['source'] == '3mdad' and rec['subject'] in mdad_test_subjects:
            raise ValueError(f'3MDAD test 司机泄漏: {rec["id"]}')
        if rec['source'] == '3mdad' and rec['split'] not in ('train', 'val'):
            raise ValueError(f'非法 split: {rec["id"]} -> {rec["split"]}')

        local_src: Path = rec['_local_src']
        if not local_src.is_file():
            raise FileNotFoundError(f'原图不存在: {local_src}')
        actual_sha = digest(local_src)
        if actual_sha != rec['image_sha256']:
            raise ValueError(f'原图 SHA-256 与清单不符: {rec["id"]}')

        if actual_sha in mdad_test_hashes:
            raise ValueError(f'与 3MDAD test 图像哈希重合: {rec["id"]}')
        if actual_sha in sf_eval_hashes:
            raise ValueError(f'与 State Farm eval 图像哈希重合: {rec["id"]}')
        if actual_sha in ext_hashes:
            raise ValueError(f'与外部测试集图像哈希重合: {rec["id"]}')

    return {
        'train_val_disjoint_subjects_and_sha256': True,
        'eval_drivers_excluded': sorted(EVAL_DRIVERS),
        'mdad_test_subjects_excluded': len(mdad_test_subjects),
        'mdad_test_images_checked': len(mdad_test_hashes),
        'statefarm_eval_images_checked': len(sf_eval_hashes),
        'external_benchmark_images_checked': ext_checked_count,
        'overlap_found': 0,
    }


def build_readme(summary: dict) -> str:
    return (
        "# 场景 C Phase 2：车内手机紧框审核目录（`phone_tight_review_20261127`）\n\n"
        "> **当前状态：`awaiting_human_review_not_training_ready`（无 `data.yaml`，不可直接训练）**\n\n"
        "## 1. 目录与批次\n\n"
        f"- 训练集候选（`train`，**{summary['totals']['train']} 张**，含 `COCO yolo11s` ROI 预填框）：\n"
        f"  - `review/train/train_3mdad_front_01/`：{summary['counts_by_batch'].get('train_3mdad_front_01', 0)} 张（3MDAD 正面 `AC5..AC8`，覆盖 35 位训练司机）\n"
        f"  - `review/train/train_3mdad_side_01/`：{summary['counts_by_batch'].get('train_3mdad_side_01', 0)} 张（3MDAD 侧面 `AC5..AC8`，覆盖 35 位训练司机）\n"
        f"  - `review/train/train_statefarm_01/`：{summary['counts_by_batch'].get('train_statefarm_01', 0)} 张（State Farm `c1..c4`，覆盖 23 位训练司机）\n"
        f"- 验证集候选（`val`，**{summary['totals']['val']} 张**，**故意无模型预填**）：\n"
        f"  - `review/val/val_3mdad_01/`：{summary['counts_by_batch'].get('val_3mdad_01', 0)} 张（3MDAD 独立 5 位 `val` 司机 `front/side` `AC5..AC8`）\n\n"
        "## 2. X-AnyLabeling 人工审核规范\n\n"
        "1. **类别统一为 `phone`**：所有矩形框标签必须是 `phone`（不要使用 `texting` / `calling`）。\n"
        "2. **只框手机本体紧框**：四边紧贴可见手机机身/手机壳；**不再包含手掌、手腕或人脸**。\n"
        "3. **遮挡判定边界**：\n"
        "   - 若机身局部被手指握住遮挡，但仍能明确看到机身边缘、屏幕或手机壳轮廓，正常框出可见机身外接矩形；\n"
        "   - 若手机被手掌/身体完全遮挡或像素糊到无法辨认（只能靠姿势猜），**直接删空全部框并保存**（导出时会整张排除，**绝不作为背景**）。\n"
        "4. **`val_3mdad_01` 故意无预填**：为保持验证集无偏，请从零框出可见手机或确认无框排除。\n"
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--base', type=Path, default=registry.path('train_targeted_round4'))
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--prefill-model', type=Path, default=DEFAULT_PREFILL_MODEL)
    parser.add_argument('--prefill-conf', type=float, default=0.12)
    parser.add_argument('--mdad-train-per-cell', type=int, default=1)
    parser.add_argument('--sf-train-per-cell', type=int, default=2)
    parser.add_argument('--mdad-val-per-cell', type=int, default=2)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--batch-size', type=int, default=16)
    args = parser.parse_args()

    out = args.output.resolve()
    if out.exists():
        raise SystemExit(f'输出目录已存在，拒绝覆盖: {out}')

    base_dir = args.base.resolve()
    prefill_model_path = args.prefill_model.expanduser().resolve()
    if not prefill_model_path.is_file():
        raise FileNotFoundError(f'预填模型不存在: {prefill_model_path}')
    weights_hash = digest(prefill_model_path)

    from ultralytics import YOLO
    model = YOLO(str(prefill_model_path))
    if model.names == PHONE_NAMES or model.names.get(COCO_CELL_PHONE_ID) != 'cell phone':
        raise ValueError(
            f'预填模型必须为 COCO 模型 (names[67]=="cell phone")，禁止使用单类 phone_v0: {model.names}'
        )

    print(f'读取 round4 正样本候选池: {base_dir}', flush=True)
    mdad_train_pool, sf_train_pool, mdad_val_pool = load_round4_positive_pools(base_dir)
    train_pool = mdad_train_pool + sf_train_pool
    print(
        f'候选池规模: 3MDAD train={len(mdad_train_pool)}, State Farm train={len(sf_train_pool)}, '
        f'3MDAD val={len(mdad_val_pool)}',
        flush=True,
    )

    print(f'使用 COCO {prefill_model_path.name} (conf>={args.prefill_conf}) 为 train 池生成紧框候选 ...', flush=True)
    proposals_by_id, scores_by_id = run_coco_prefill(model, train_pool, args.prefill_conf, args.batch_size)

    # Stratified selection
    selected: list[dict] = []

    # 3MDAD train front & side
    mdad_train_groups: dict[tuple[str, str, str], list[dict]] = defaultdict(list)
    for r in mdad_train_pool:
        mdad_train_groups[(r['view'], r['subject'], r['source_action'])].append(r)

    for view, batch_name in (('front', 'train_3mdad_front_01'), ('side', 'train_3mdad_side_01')):
        cells = sorted(
            (k for k in mdad_train_groups if k[0] == view),
            key=lambda k: (k[2], int(k[1][1:])),
        )
        for idx, cell in enumerate(cells):
            picks = pick_train_cell_rows(
                mdad_train_groups[cell],
                scores_by_id,
                count=args.mdad_train_per_cell,
                seed=args.seed + idx,
                prefill_conf=args.prefill_conf,
            )
            for r in picks:
                selected.append({**r, '_batch': batch_name, '_proposals': proposals_by_id.get(r['id'], [])})

    # State Farm train
    sf_train_groups: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for r in sf_train_pool:
        sf_train_groups[(r['subject'], r['source_action'])].append(r)

    for idx, cell in enumerate(sorted(sf_train_groups, key=lambda k: (k[1], k[0]))):
        picks = pick_train_cell_rows(
            sf_train_groups[cell],
            scores_by_id,
            count=args.sf_train_per_cell,
            seed=args.seed + 1000 + idx,
            prefill_conf=args.prefill_conf,
        )
        for r in picks:
            selected.append({**r, '_batch': 'train_statefarm_01', '_proposals': proposals_by_id.get(r['id'], [])})

    # 3MDAD val (strictly NO model scores, NO prefill)
    mdad_val_groups: dict[tuple[str, str, str], list[dict]] = defaultdict(list)
    for r in mdad_val_pool:
        mdad_val_groups[(r['view'], r['subject'], r['source_action'])].append(r)

    for cell in sorted(mdad_val_groups, key=lambda k: (k[0], k[2], int(k[1][1:]))):
        picks = pick_val_cell_rows(mdad_val_groups[cell], count=args.mdad_val_per_cell)
        for r in picks:
            selected.append({**r, '_batch': 'val_3mdad_01', '_proposals': []})

    print(f'选样完成共 {len(selected)} 张，执行防泄漏与原图校验 ...', flush=True)
    anti_leakage = verify_anti_leakage(selected)

    # Write output directory only after all validations pass
    out.mkdir(parents=True)
    manifest_rows: list[dict] = []
    status_rows: list[dict] = []
    initial_hashes: dict[str, str] = {}

    for rec in selected:
        split = rec['split']
        batch_name = rec['_batch']
        stem = rec['id']
        folder = out / 'review' / split / batch_name
        folder.mkdir(parents=True, exist_ok=True)

        ext = rec['_local_src'].suffix.lower() or '.jpg'
        img_path = folder / f'{stem}{ext}'
        json_path = folder / f'{stem}.json'
        img_path.symlink_to(rec['_local_src'])

        shapes = []
        if split == 'train':
            for p in rec['_proposals']:
                x1, y1, x2, y2 = p['xyxy']
                shapes.append({
                    'label': PHONE_NAMES[0],
                    'shape_type': 'rectangle',
                    'points': [
                        [round(x1, 2), round(y1, 2)],
                        [round(x2, 2), round(y1, 2)],
                        [round(x2, 2), round(y2, 2)],
                        [round(x1, 2), round(y2, 2)],
                    ],
                    'group_id': None,
                    'flags': {},
                    'score': round(float(p['confidence']), 4),
                    'description': f'COCO yolo11s ({p["origin"]}, conf>={args.prefill_conf:.2f}) — verify tight phone box or delete',
                })

        desc = (
            'Tight phone-body box ONLY (exclude hand/face). Delete all boxes if phone is not visible (excluded, not background).'
            if split == 'train'
            else 'Unbiased validation image (intentionally no model prefill). Box visible phone body tightly or leave empty to exclude.'
        )
        write_json(json_path, {
            'version': '4.1.0',
            'flags': {},
            'checked': False,
            'shapes': shapes,
            'imagePath': img_path.name,
            'imageData': None,
            'imageHeight': rec['_img_h'],
            'imageWidth': rec['_img_w'],
            'description': desc,
        })
        # Ensure every emitted JSON parses cleanly via phone_json_to_yolo
        phone_json_to_yolo(json_path)

        initial_hashes[stem] = digest(json_path)
        max_conf = max((p['confidence'] for p in rec['_proposals']), default=0.0) if split == 'train' else 0.0
        manifest_rows.append({
            'id': stem,
            'source': rec['source'],
            'subject': rec['subject'],
            'view': rec['view'],
            'split': split,
            'source_action': rec['source_action'],
            'source_behavior': rec['source_behavior'],
            'source_image': rec['source_image'],
            'image_sha256': rec['image_sha256'],
            'image': str(img_path.relative_to(out)),
            'annotation_json': str(json_path.relative_to(out)),
            'review_batch': batch_name,
            'prefill_boxes': len(shapes),
            'prefill_max_conf': round(max_conf, 4) if shapes else '',
        })
        status_rows.append({
            'id': stem,
            'split': split,
            'review_batch': batch_name,
            'source': rec['source'],
            'source_action': rec['source_action'],
            'source_behavior': rec['source_behavior'],
            'decision': 'pending',
            'note': '',
        })

    write_csv(out / 'manifest.csv', manifest_rows)
    write_csv(out / 'review_status.csv', status_rows)
    (out / 'exclusions.csv').write_text('id,reason\n', encoding='utf-8')
    write_json(out / 'review_initial_hashes.json', initial_hashes)

    counts_by_batch = dict(sorted(Counter(r['review_batch'] for r in manifest_rows).items()))
    prefilled_by_batch = {
        b: sum(1 for r in manifest_rows if r['review_batch'] == b and r['prefill_boxes'] > 0)
        for b in counts_by_batch
    }
    counts_by_source_view_action = {
        f'{s}/{v}/{a}': c
        for (s, v, a), c in sorted(Counter((r['source'], r['view'], r['source_action']) for r in manifest_rows).items())
    }
    summary = {
        'status': 'awaiting_human_review_not_training_ready',
        'created': datetime.now().astimezone().isoformat(),
        'task': 'phone_det',
        'target_label': PHONE_NAMES[0],
        'base_dataset': str(base_dir),
        'prefill_model': str(prefill_model_path),
        'prefill_model_sha256': weights_hash,
        'prefill_conf': args.prefill_conf,
        'val_prefill': False,
        'totals': {
            'train': sum(1 for r in manifest_rows if r['split'] == 'train'),
            'val': sum(1 for r in manifest_rows if r['split'] == 'val'),
            'all': len(manifest_rows),
        },
        'counts_by_batch': counts_by_batch,
        'prefilled_images_by_batch': prefilled_by_batch,
        'prefilled_train_total': sum(1 for r in manifest_rows if r['split'] == 'train' and r['prefill_boxes'] > 0),
        'counts_by_source_view_action': counts_by_source_view_action,
        'anti_leakage': anti_leakage,
        'auto_accepted': 0,
    }
    write_json(out / 'summary.json', summary)
    (out / 'README.md').write_text(build_readme(summary), encoding='utf-8')

    if digest(prefill_model_path) != weights_hash:
        raise ValueError('预填模型文件在运行过程中发生变化')

    manifest_sha = digest(out / 'manifest.csv')
    print(json.dumps({**summary, 'manifest_sha256': manifest_sha}, ensure_ascii=False, indent=2), flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
