#!/usr/bin/env python3
"""Build phone_det_v0 single-class dataset from COCO phone subset + reused in-car backgrounds.

Read-only with respect to raw sources and existing behavior datasets. Refuses to overwrite
existing output directories and runs full anti-leakage checks before writing anything.

    ./.venv/bin/python yolo_phone/builders/build_phone_dataset.py
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path

BASE = Path(__file__).resolve().parents[1]
if str(BASE) not in sys.path:
    sys.path.insert(0, str(BASE))

from core import registry, sources
from core.io import csv_rows, digest, write_csv, write_json
from core.labels import PHONE_NAMES, validate_phone_label
from core.splits import EVAL_DRIVERS, check_disjoint

EMPTY_SHA256 = hashlib.sha256(b'').hexdigest()
EXTERNAL_BENCHMARK_ROOT = Path('/Users/arc928/Downloads/Multi-Class Driver Behavior Image Dataset')
DEFAULT_OUTPUT = BASE / 'data' / 'phone_det_v0_20261126'


def collect_external_non_sf_hashes(root: Path, sf_train_dir: Path) -> tuple[set[str], int]:
    """Compute SHA-256 for the non-State-Farm images in the external benchmark directory."""
    if not root.is_dir():
        return set(), 0
    sf_by_size: dict[int, list[Path]] = {}
    for p in sf_train_dir.rglob('*.jpg'):
        sf_by_size.setdefault(p.stat().st_size, []).append(p)
    sf_hash_cache: dict[Path, str] = {}

    non_sf_hashes: set[str] = set()
    for p in sorted(root.rglob('*')):
        if not p.is_file() or p.name.startswith('.') or p.suffix.lower() not in ('.jpg', '.jpeg', '.png'):
            continue
        sz = p.stat().st_size
        h = digest(p)
        is_sf = False
        if sz in sf_by_size:
            for sp in sf_by_size[sz]:
                if sp not in sf_hash_cache:
                    sf_hash_cache[sp] = digest(sp)
                if sf_hash_cache[sp] == h:
                    is_sf = True
                    break
        if not is_sf:
            non_sf_hashes.add(h)
    return non_sf_hashes, len(non_sf_hashes)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--coco-root', type=Path, default=None, help='Defaults to config/sources.yaml coco_phone root')
    parser.add_argument('--incar-base', type=Path, default=registry.path('train_targeted_round4'))
    parser.add_argument('--output', type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()

    out = args.output.resolve()
    if out.exists():
        raise SystemExit(f'输出目录已存在，拒绝覆盖: {out}')

    coco_root = (args.coco_root.expanduser().resolve() if args.coco_root else sources.root('coco_phone').resolve())
    src_cfg = sources.load()
    coco_recorded = src_cfg['coco_phone']['recorded'].rstrip('/') if 'coco_phone' in src_cfg else str(coco_root)

    sel_path = coco_root / 'selection.json'
    if not sel_path.is_file():
        raise FileNotFoundError(f'缺少 COCO 筛选清单: {sel_path}')
    selection = json.loads(sel_path.read_text(encoding='utf-8'))

    records: list[dict] = []

    # 1. COCO phone positives + confusable hard negatives
    for item in selection['items']:
        split = 'train' if item['split'] == 'train2017' else 'val'
        rec_id = f"coco_{item['split']}_{item['coco_id']:012d}"
        role = item['role']
        is_pos = role == 'positive'
        label_text = '\n'.join(item['yolo_lines']) + ('\n' if item['yolo_lines'] else '')
        validate_phone_label(label_text, is_positive=is_pos, image_label=rec_id)

        source_image = f"{coco_recorded}/{item['rel_path']}"
        local_src = Path(sources.localize(source_image)) if args.coco_root is None else (coco_root / item['rel_path'])
        if not local_src.is_file():
            raise FileNotFoundError(f'COCO 图片缺失: {local_src}')
        if digest(local_src) != item['sha256']:
            raise ValueError(f'COCO 图片 SHA-256 不符: {rec_id}')

        records.append({
            'id': rec_id,
            'source': 'coco_phone',
            'role': role,
            'subject': f"coco_{item['coco_id']}",
            'view': 'coco_wild',
            'split': split,
            'source_action': 'cell_phone' if is_pos else ','.join(item.get('hard_neg_objects', [])),
            'source_image': source_image,
            'local_src': local_src,
            'image_sha256': item['sha256'],
            'label_text': label_text,
            'box_count': len(item['yolo_lines']),
        })

    # 2. Reuse verified pure in-car background images from train_targeted_round4
    incar_manifest = args.incar_base.resolve() / 'manifest.csv'
    incar_rows = csv_rows(incar_manifest)
    bg_rows = [
        r for r in incar_rows
        if r['label_sha256'] == EMPTY_SHA256
        and r['annotation_classes'] == ''
        and r['split'] in ('train', 'val')
    ]
    train_sf = sum(1 for r in bg_rows if r['split'] == 'train' and r['source'] == 'statefarm')
    train_mdad = sum(1 for r in bg_rows if r['split'] == 'train' and r['source'] == '3mdad')
    val_mdad = sum(1 for r in bg_rows if r['split'] == 'val' and r['source'] == '3mdad')
    if (train_sf, train_mdad, val_mdad) != (528, 1398, 99) or len(bg_rows) != 2025:
        raise ValueError(
            f'复用车内背景数量异常: got train_sf={train_sf}, train_mdad={train_mdad}, val_mdad={val_mdad}, '
            f'total={len(bg_rows)}; expected (528, 1398, 99), total=2025'
        )

    for r in bg_rows:
        local_src = Path(sources.localize(r['source_image']))
        if not local_src.is_file():
            raise FileNotFoundError(f'车内背景原图缺失: {local_src}')
        if digest(local_src) != r['image_sha256']:
            raise ValueError(f'车内背景 SHA-256 不符: {r["id"]}')
        validate_phone_label('', is_positive=False, image_label=r['id'])

        records.append({
            'id': r['id'],
            'source': r['source'],
            'role': 'incar_background',
            'subject': r['subject'],
            'view': r['view'],
            'split': r['split'],
            'source_action': r['source_action'],
            'source_image': r['source_image'],
            'local_src': local_src,
            'image_sha256': r['image_sha256'],
            'label_text': '',
            'box_count': 0,
        })

    # 3. Mandatory anti-leakage checks BEFORE touching disk
    check_disjoint(records)

    mdad_review_rows = csv_rows(registry.path('mdad_review_v1') / 'manifest.csv')
    mdad_test_rows = [r for r in mdad_review_rows if r['source'] == '3mdad' and r['split'] == 'test']
    mdad_test_subjects = {r['subject'] for r in mdad_test_rows}
    mdad_test_hashes = {r['image_sha256'] for r in mdad_test_rows}

    sf_base_root = registry.path('statefarm_base_1of8')
    sf_eval_rows = [r for r in csv_rows(sf_base_root / 'manifest.csv') if r['split'] == 'val']
    sf_eval_hashes = {digest(sf_base_root / r['image']) for r in sf_eval_rows}

    sf_raw_train = sources.root('statefarm').resolve() / 'imgs' / 'train'
    ext_hashes, ext_checked_count = collect_external_non_sf_hashes(EXTERNAL_BENCHMARK_ROOT, sf_raw_train)

    for rec in records:
        if rec['source'] == 'statefarm' and rec['subject'] in EVAL_DRIVERS:
            raise ValueError(f'State Farm eval 司机泄漏: {rec["id"]}')
        if rec['source'] == '3mdad' and rec['subject'] in mdad_test_subjects:
            raise ValueError(f'3MDAD test 司机泄漏: {rec["id"]}')
        h = rec['image_sha256']
        if h in mdad_test_hashes:
            raise ValueError(f'与 3MDAD test 图像哈希重合: {rec["id"]}')
        if h in sf_eval_hashes:
            raise ValueError(f'与 State Farm eval 图像哈希重合: {rec["id"]}')
        if h in ext_hashes:
            raise ValueError(f'与外部测试集图像哈希重合: {rec["id"]}')

    # 4. Write dataset directory, symlinks, labels, manifest, data.yaml, summary.json
    for sub in ('images/train', 'images/val', 'labels/train', 'labels/val'):
        (out / sub).mkdir(parents=True, exist_ok=True)

    manifest_rows: list[dict] = []
    for rec in records:
        split = rec['split']
        ext = rec['local_src'].suffix.lower() or '.jpg'
        rel_img = f"images/{split}/{rec['id']}{ext}"
        rel_lbl = f"labels/{split}/{rec['id']}.txt"
        dst_img = out / rel_img
        dst_lbl = out / rel_lbl
        os.symlink(rec['local_src'], dst_img)
        dst_lbl.write_text(rec['label_text'], encoding='utf-8')
        lbl_sha = digest(dst_lbl)

        manifest_rows.append({
            'id': rec['id'],
            'source': rec['source'],
            'role': rec['role'],
            'subject': rec['subject'],
            'view': rec['view'],
            'split': split,
            'source_action': rec['source_action'],
            'source_image': rec['source_image'],
            'image_sha256': rec['image_sha256'],
            'image': rel_img,
            'label': rel_lbl,
            'label_sha256': lbl_sha,
            'box_count': rec['box_count'],
        })

    write_csv(out / 'manifest.csv', manifest_rows)
    (out / 'data.yaml').write_text(
        f'path: {out}\n'
        'train: images/train\n'
        'val: images/val\n'
        'names:\n'
        f'  0: {PHONE_NAMES[0]}\n',
        encoding='utf-8',
    )

    counts = {
        f'{s}/{src}/{role}': c
        for (s, src, role), c in sorted(
            Counter((r['split'], r['source'], r['role']) for r in manifest_rows).items()
        )
    }
    boxes = {
        f'{s}/{role}': sum(r['box_count'] for r in manifest_rows if r['split'] == s and r['role'] == role)
        for s in ('train', 'val')
        for role in ('positive',)
    }
    summary = {
        'created_at': datetime.now().astimezone().isoformat(),
        'task': 'phone_det',
        'names': PHONE_NAMES,
        'totals': {
            'train': sum(1 for r in manifest_rows if r['split'] == 'train'),
            'val': sum(1 for r in manifest_rows if r['split'] == 'val'),
            'all': len(manifest_rows),
        },
        'counts_by_split_source_role': counts,
        'box_counts': boxes,
        'anti_leakage': {
            'train_val_disjoint_subjects_and_sha256': True,
            'eval_drivers_excluded': sorted(EVAL_DRIVERS),
            'mdad_test_subjects_excluded': len(mdad_test_subjects),
            'mdad_test_images_checked': len(mdad_test_hashes),
            'statefarm_eval_images_checked': len(sf_eval_hashes),
            'external_benchmark_images_checked': ext_checked_count,
            'overlap_found': 0,
        },
        'sources': {
            'coco_phone': str(coco_root),
            'incar_base': str(args.incar_base.resolve()),
        },
    }
    write_json(out / 'summary.json', summary)
    manifest_sha = digest(out / 'manifest.csv')
    print(json.dumps({**summary, 'manifest_sha256': manifest_sha}, ensure_ascii=False, indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
