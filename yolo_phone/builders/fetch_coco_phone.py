#!/usr/bin/env python3
"""Selectively download COCO 2017 cell phone positives and confusable hard negatives.

Avoids downloading the full 19 GB COCO 2017 archive. Uses HTTP URLs because COCO S3
HTTPS endpoints can hang on this host.

    ./.venv/bin/python -u yolo_phone/builders/fetch_coco_phone.py
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
import time
import urllib.error
import urllib.request
import zipfile
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path

from PIL import Image

BASE = Path(__file__).resolve().parents[1]
if str(BASE) not in sys.path:
    sys.path.insert(0, str(BASE))

DEFAULT_OUTPUT = Path('/Users/arc928/Downloads/coco2017_phone_subset')
ANNOTATIONS_URL = 'http://images.cocodataset.org/annotations/annotations_trainval2017.zip'
IMAGE_BASE_URL = 'http://images.cocodataset.org'

PRIMARY_CONFUSABLES = (
    'bottle',
    'cup',
    'remote',
    'book',
    'wine glass',
    'toothbrush',
    'handbag',
    'scissors',
)
SECONDARY_CONFUSABLES = (
    'fork',
    'knife',
    'spoon',
    'bowl',
    'banana',
    'apple',
    'sandwich',
    'donut',
    'cake',
)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def verify_image(path: Path) -> tuple[int, int] | None:
    try:
        with Image.open(path) as im:
            im.verify()
        with Image.open(path) as im:
            return im.size
    except Exception:
        return None


def download_with_retry(url: str, dest: Path, timeout: int = 20, max_retries: int = 4) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + '.part')
    last_err: Exception | None = None
    for attempt in range(max_retries):
        try:
            req = urllib.request.Request(url, headers={'User-Agent': 'yuAn-coco-fetcher/1.0'})
            with urllib.request.urlopen(req, timeout=timeout) as resp, open(part, 'wb') as out:
                while True:
                    chunk = resp.read(1 << 16)
                    if not chunk:
                        break
                    out.write(chunk)
            part.replace(dest)
            return
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            last_err = exc
            if part.exists():
                part.unlink(missing_ok=True)
            if attempt + 1 < max_retries:
                time.sleep(1.5 * (2 ** attempt))
    raise RuntimeError(f'下载失败 {url}: {last_err}')


def ensure_annotations(output_dir: Path) -> dict[str, Path]:
    ann_dir = output_dir / 'annotations'
    train_json = ann_dir / 'instances_train2017.json'
    val_json = ann_dir / 'instances_val2017.json'
    if train_json.is_file() and val_json.is_file():
        print(f'复用已有 COCO 标注: {ann_dir}', flush=True)
        return {'train2017': train_json, 'val2017': val_json}

    ann_dir.mkdir(parents=True, exist_ok=True)
    zip_path = ann_dir / 'annotations_trainval2017.zip'
    print(f'正在下载 COCO 2017 标注压缩包 (~241 MB): {ANNOTATIONS_URL}', flush=True)
    download_with_retry(ANNOTATIONS_URL, zip_path, timeout=60, max_retries=4)
    print('正在解压 instances_train2017.json 与 instances_val2017.json ...', flush=True)
    targets = {
        'annotations/instances_train2017.json': train_json,
        'annotations/instances_val2017.json': val_json,
    }
    with zipfile.ZipFile(zip_path) as zf:
        for member, out_path in targets.items():
            part = out_path.with_name(out_path.name + '.part')
            with zf.open(member) as src, open(part, 'wb') as dst:
                while True:
                    chunk = src.read(1 << 20)
                    if not chunk:
                        break
                    dst.write(chunk)
            part.replace(out_path)
    zip_path.unlink(missing_ok=True)
    return {'train2017': train_json, 'val2017': val_json}


def select_split(
    split: str,
    json_path: Path,
    neg_target: int,
    seed: int,
    clock_neg: int = 0,
    car_neg: int = 0,
) -> tuple[list[dict], dict]:
    print(f'解析 {split} 标注: {json_path.name} ...', flush=True)
    data = json.loads(json_path.read_text(encoding='utf-8'))

    cat_by_name = {c['name']: int(c['id']) for c in data['categories']}
    cat_by_id = {int(c['id']): c['name'] for c in data['categories']}
    cell_phone_id = cat_by_name['cell phone']
    person_id = cat_by_name['person']
    car_id = cat_by_name['car']
    clock_id = cat_by_name['clock']
    if cell_phone_id != 77 or person_id != 1:
        raise ValueError(f'COCO 类别 id 异常: cell phone={cell_phone_id}, person={person_id}')

    primary_ids = {cat_by_name[name] for name in PRIMARY_CONFUSABLES}
    secondary_ids = {cat_by_name[name] for name in SECONDARY_CONFUSABLES}

    images_by_id = {int(im['id']): im for im in data['images']}
    anns_by_img: dict[int, list[dict]] = defaultdict(list)
    cats_by_img: dict[int, set[int]] = defaultdict(set)
    for ann in data['annotations']:
        img_id = int(ann['image_id'])
        cid = int(ann['category_id'])
        anns_by_img[img_id].append(ann)
        cats_by_img[img_id].add(cid)

    # Every image containing ANY cell phone annotation (even iscrowd==1 or tiny box)
    # is strictly barred from the negative pool.
    all_phone_img_ids = sorted(img_id for img_id, cids in cats_by_img.items() if cell_phone_id in cids)

    items: list[dict] = []
    excluded_crowd_or_tiny = 0
    kept_boxes = 0
    filtered_tiny_boxes = 0
    filtered_crowd_boxes = 0

    for img_id in all_phone_img_ids:
        im = images_by_id[img_id]
        w, h = float(im['width']), float(im['height'])
        yolo_lines: list[str] = []
        for ann in anns_by_img[img_id]:
            if int(ann['category_id']) != cell_phone_id:
                continue
            if int(ann.get('iscrowd', 0)) != 0:
                filtered_crowd_boxes += 1
                continue
            bx, by, bw, bh = map(float, ann['bbox'])
            x1 = max(0.0, min(w, bx))
            y1 = max(0.0, min(h, by))
            x2 = max(0.0, min(w, bx + bw))
            y2 = max(0.0, min(h, by + bh))
            cw, ch = x2 - x1, y2 - y1
            if cw < 8.0 or ch < 8.0 or cw * ch < 100.0:
                filtered_tiny_boxes += 1
                continue
            cx = (x1 + x2) / 2.0 / w
            cy = (y1 + y2) / 2.0 / h
            nw = cw / w
            nh = ch / h
            yolo_lines.append(f'0 {cx:.6f} {cy:.6f} {nw:.6f} {nh:.6f}')

        if not yolo_lines:
            excluded_crowd_or_tiny += 1
            continue

        kept_boxes += len(yolo_lines)
        items.append({
            'coco_id': img_id,
            'split': split,
            'role': 'positive',
            'file_name': im['file_name'],
            'rel_path': f'images/{split}/{im["file_name"]}',
            'width': int(im['width']),
            'height': int(im['height']),
            'yolo_lines': yolo_lines,
            'hard_neg_objects': [],
        })

    phone_banned = set(all_phone_img_ids)
    primary_pool = sorted(
        img_id for img_id, cids in cats_by_img.items()
        if img_id not in phone_banned and person_id in cids and (cids & primary_ids)
    )
    secondary_pool = sorted(
        img_id for img_id, cids in cats_by_img.items()
        if img_id not in phone_banned
        and person_id in cids
        and not (cids & primary_ids)
        and (cids & secondary_ids)
    )

    rng = random.Random(seed)
    rng.shuffle(primary_pool)
    rng.shuffle(secondary_pool)

    chosen_negs = primary_pool[:neg_target]
    if len(chosen_negs) < neg_target:
        chosen_negs.extend(secondary_pool[: neg_target - len(chosen_negs)])

    chosen_set = set(chosen_negs)
    extra_clock_kept = extra_car_kept = 0
    if split == 'train2017' and (clock_neg > 0 or car_neg > 0):
        total_neg_target = neg_target + clock_neg + car_neg
        clock_pool = sorted(
            img_id for img_id, cids in cats_by_img.items()
            if img_id not in phone_banned and img_id not in chosen_set and person_id in cids and clock_id in cids
        )
        random.Random(seed + 1).shuffle(clock_pool)
        take_clock = clock_pool[:clock_neg]
        chosen_negs.extend(take_clock)
        chosen_set.update(take_clock)
        extra_clock_kept = len(take_clock)

        car_need = total_neg_target - len(chosen_negs) if car_neg > 0 else 0
        car_pool = sorted(
            img_id for img_id, cids in cats_by_img.items()
            if img_id not in phone_banned and img_id not in chosen_set and person_id in cids and car_id in cids
        )
        random.Random(seed + 2).shuffle(car_pool)
        take_car = car_pool[:max(0, car_need)]
        chosen_negs.extend(take_car)
        chosen_set.update(take_car)
        extra_car_kept = len(take_car)

        # Deterministic backfill from remaining primary / secondary / car pools to hit exact target
        if len(chosen_negs) < total_neg_target:
            for pool in (primary_pool, car_pool, secondary_pool):
                for img_id in pool:
                    if img_id not in chosen_set:
                        chosen_negs.append(img_id)
                        chosen_set.add(img_id)
                        if len(chosen_negs) >= total_neg_target:
                            break
                if len(chosen_negs) >= total_neg_target:
                    break

    match_cat_ids = primary_ids | secondary_ids
    if split == 'train2017' and (clock_neg > 0 or car_neg > 0):
        match_cat_ids = match_cat_ids | {clock_id, car_id}

    for img_id in sorted(chosen_negs):
        im = images_by_id[img_id]
        matched = sorted(cat_by_id[c] for c in (cats_by_img[img_id] & match_cat_ids))
        items.append({
            'coco_id': img_id,
            'split': split,
            'role': 'hard_negative',
            'file_name': im['file_name'],
            'rel_path': f'images/{split}/{im["file_name"]}',
            'width': int(im['width']),
            'height': int(im['height']),
            'yolo_lines': [],
            'hard_neg_objects': matched,
        })

    stats = {
        'all_phone_images': len(all_phone_img_ids),
        'positive_images_kept': sum(1 for x in items if x['role'] == 'positive'),
        'excluded_phone_only_crowd_or_tiny': excluded_crowd_or_tiny,
        'kept_boxes': kept_boxes,
        'filtered_crowd_boxes': filtered_crowd_boxes,
        'filtered_tiny_boxes': filtered_tiny_boxes,
        'primary_neg_pool': len(primary_pool),
        'secondary_neg_pool': len(secondary_pool),
        'hard_negative_images_kept': sum(1 for x in items if x['role'] == 'hard_negative'),
    }
    if split == 'train2017' and (clock_neg > 0 or car_neg > 0):
        stats['clock_neg_kept'] = extra_clock_kept
        stats['car_neg_kept'] = extra_car_kept
    print(f'  {split} 筛选统计: {stats}', flush=True)
    return items, stats


def fetch_one_image(item: dict, output_dir: Path) -> tuple[dict, bool, str]:
    dest = output_dir / item['rel_path']
    if dest.is_file() and verify_image(dest) is not None:
        item['sha256'] = sha256_file(dest)
        return item, True, 'cached'

    url = f"{IMAGE_BASE_URL}/{item['split']}/{item['file_name']}"
    try:
        download_with_retry(url, dest, timeout=20, max_retries=4)
        dims = verify_image(dest)
        if dims is None:
            dest.unlink(missing_ok=True)
            return item, False, 'corrupt_image'
        item['sha256'] = sha256_file(dest)
        return item, True, 'downloaded'
    except Exception as exc:
        return item, False, str(exc)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument('--train-neg', type=int, default=2000)
    parser.add_argument('--clock-neg', type=int, default=0)
    parser.add_argument('--car-neg', type=int, default=0)
    parser.add_argument('--val-neg', type=int, default=200)
    parser.add_argument('--selection-name', default='selection.json')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--workers', type=int, default=16)
    args = parser.parse_args()

    out = args.output.expanduser().resolve()
    out.mkdir(parents=True, exist_ok=True)
    ann_paths = ensure_annotations(out)

    train_items, train_stats = select_split(
        'train2017', ann_paths['train2017'], args.train_neg, args.seed,
        clock_neg=args.clock_neg, car_neg=args.car_neg,
    )
    val_items, val_stats = select_split('val2017', ann_paths['val2017'], args.val_neg, args.seed)
    all_items = train_items + val_items

    print(f'开始并发下载/核验 {len(all_items)} 张 COCO 图片 (workers={args.workers}) ...', flush=True)
    t0 = time.time()
    downloaded = cached = 0
    failures: list[tuple[str, str]] = []

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(fetch_one_image, item, out): item for item in all_items}
        for i, fut in enumerate(as_completed(futures), 1):
            item, ok, status = fut.result()
            if ok:
                if status == 'cached':
                    cached += 1
                else:
                    downloaded += 1
            else:
                failures.append((item['rel_path'], status))
            if i % 500 == 0 or i == len(all_items):
                print(f'  进度 {i}/{len(all_items)} | 新下载={downloaded} 复用={cached} 失败={len(failures)} '
                      f'({time.time() - t0:.1f}s)', flush=True)

    if failures:
        print(f'!! 下载失败 {len(failures)} 张（可重跑自动续传），前 10 条: {failures[:10]}', flush=True)
        return 1

    # Preserve deterministic order in selection.json
    all_items.sort(key=lambda x: (x['split'], x['role'], x['coco_id']))
    total_bytes = sum((out / x['rel_path']).stat().st_size for x in all_items)
    selection = {
        'created_at': datetime.now().astimezone().isoformat(),
        'source': 'COCO 2017 (http://images.cocodataset.org)',
        'license_note': 'COCO annotations CC BY 4.0; images subject to Flickr terms of use',
        'params': {
            'train_neg': args.train_neg,
            'clock_neg': args.clock_neg,
            'car_neg': args.car_neg,
            'val_neg': args.val_neg,
            'seed': args.seed,
            'min_box_side_px': 8,
            'min_box_area_px': 100,
            'primary_confusables': list(PRIMARY_CONFUSABLES),
            'secondary_confusables': list(SECONDARY_CONFUSABLES),
        },
        'stats': {
            'train2017': train_stats,
            'val2017': val_stats,
            'total_images': len(all_items),
            'total_image_mb': round(total_bytes / (1024 * 1024), 2),
        },
        'items': all_items,
    }
    sel_name = Path(args.selection_name).name
    (out / sel_name).write_text(json.dumps(selection, ensure_ascii=False, indent=2), encoding='utf-8')
    readme_name = 'README.txt' if sel_name == 'selection.json' else f'{Path(sel_name).stem}_README.txt'
    (out / readme_name).write_text(
        f"COCO 2017 selective phone subset ({sel_name})\n"
        f"Created: {selection['created_at']}\n"
        f"train2017: {train_stats['positive_images_kept']} positives ({train_stats['kept_boxes']} boxes), "
        f"{train_stats['hard_negative_images_kept']} hard negatives\n"
        f"val2017: {val_stats['positive_images_kept']} positives ({val_stats['kept_boxes']} boxes), "
        f"{val_stats['hard_negative_images_kept']} hard negatives\n"
        f"Total image size: {selection['stats']['total_image_mb']} MB\n",
        encoding='utf-8',
    )
    print(f'完成！总计 {len(all_items)} 张 ({selection["stats"]["total_image_mb"]} MB) → {out}', flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
