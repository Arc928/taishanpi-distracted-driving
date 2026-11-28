#!/usr/bin/env python3
"""Export domain-balanced phone_det_v1 dataset from expanded COCO + reviewed in-car tight boxes.

Combines:
  1. COCO 2017 cell phone positives + expanded confusable hard negatives (selection_v1.json)
  2. Human-reviewed tight phone positives from phone_tight_review_v1 (empty -> excluded, never background)
  3. Balanced in-car pure backgrounds from train_targeted_round4 (3MDAD front/side + State Farm + 3MDAD val)

Enforces full anti-leakage checks (subject splits, State Farm eval snapshot, and SHA-256 checks against
3MDAD test, State Farm eval, and external non-SF benchmark) before writing anything to disk.

    ./.venv/bin/python -u yolo_phone/builders/export_phone_v1.py \
      --confirmation "审核完了" \
      --output yolo_phone/data/phone_det_v1_20261127
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import shutil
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
from core.labels import PHONE_NAMES, phone_json_to_yolo, validate_phone_label
from core.splits import EVAL_DRIVERS, check_disjoint, check_snapshot

EMPTY_SHA256 = hashlib.sha256(b'').hexdigest()
MDAD_PRIORITY_ACTIONS = frozenset({'AC12', 'AC14', 'AC15', 'AC16'})


def decide_phone_review(row: dict, yolo_text: str, excluded: dict[str, str]) -> str:
    """Decide whether a reviewed phone_tight_review row is kept as positive or excluded.

    Source phone actions with empty boxes are always excluded (invisible phone), never background.
    """
    if row['id'] in excluded:
        return 'exclude'
    if yolo_text.strip():
        return 'positive'
    return 'exclude'


def select_balanced_backgrounds(
    bg_rows: list[dict],
    target: int,
    seed: int = 42,
    priority_actions: set[str] | frozenset[str] | None = None,
) -> list[dict]:
    """Sample up to `target` background frames evenly across (view, subject, source_action) groups."""
    if target <= 0 or not bg_rows:
        return []
    if len(bg_rows) <= target:
        return sorted(bg_rows, key=lambda r: r['id'])

    priority = set(priority_actions or ())
    groups: dict[tuple[str, str, str], list[dict]] = defaultdict(list)
    for r in bg_rows:
        groups[(r.get('view', ''), r['subject'], r['source_action'])].append(r)

    group_keys = sorted(groups.keys())
    for idx, key in enumerate(group_keys):
        items = sorted(groups[key], key=lambda r: r['id'])
        random.Random(seed + idx).shuffle(items)
        groups[key] = items

    # Within each rank, visit priority actions first while balancing across subjects and actions.
    prio_keys = [k for k in group_keys if k[2] in priority]
    other_keys = [k for k in group_keys if k[2] not in priority]
    random.Random(seed + 10000).shuffle(prio_keys)
    random.Random(seed + 20000).shuffle(other_keys)

    def _round_robin_keys(keys: list[tuple[str, str, str]]) -> list[tuple[str, str, str]]:
        by_subj: dict[tuple[str, str], list[tuple[str, str, str]]] = defaultdict(list)
        for k in keys:
            by_subj[(k[0], k[1])].append(k)
        subjs = list(by_subj.keys())
        max_len = max((len(v) for v in by_subj.values()), default=0)
        ordered: list[tuple[str, str, str]] = []
        for i in range(max_len):
            for s in subjs:
                if i < len(by_subj[s]):
                    ordered.append(by_subj[s][i])
        return ordered

    ordered_keys = _round_robin_keys(prio_keys) + _round_robin_keys(other_keys)

    picks: list[dict] = []
    max_depth = max(len(v) for v in groups.values())
    for rank in range(max_depth):
        for key in ordered_keys:
            if rank < len(groups[key]):
                picks.append(groups[key][rank])
                if len(picks) == target:
                    return picks
    return picks


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--coco-selection', type=Path, default=sources.root('coco_phone') / 'selection_v1.json')
    parser.add_argument('--incar-base', type=Path, default=registry.path('train_targeted_round4'))
    parser.add_argument('--review', type=Path, default=registry.path('phone_tight_review_v1'))
    parser.add_argument('--confirmation', required=True, help='Explicit human-review completion confirmation')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--mdad-front-bg', type=int, default=250)
    parser.add_argument('--mdad-side-bg', type=int, default=250)
    parser.add_argument('--sf-bg', type=int, default=350)
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()

    if not args.confirmation.strip():
        raise ValueError('必须提供非空的人工审核完成确认 (--confirmation)')

    out = args.output.resolve()
    if out.exists():
        raise SystemExit(f'输出目录已存在，拒绝覆盖: {out}')

    coco_sel_path = args.coco_selection.expanduser().resolve()
    if not coco_sel_path.is_file():
        raise FileNotFoundError(f'缺少 COCO 筛选清单: {coco_sel_path}')
    coco_root = coco_sel_path.parent
    src_cfg = sources.load()
    coco_recorded = src_cfg['coco_phone']['recorded'].rstrip('/') if 'coco_phone' in src_cfg else str(coco_root)

    review_dir = args.review.expanduser().resolve()
    if (review_dir / 'BUILDING.json').exists():
        raise ValueError(f'审核目录尚在构建中: {review_dir}')

    incar_base = args.incar_base.expanduser().resolve()

    # 1. Validate exclusions and reviewed tight-box JSONs
    excluded: dict[str, str] = {}
    for e in csv_rows(review_dir / 'exclusions.csv'):
        if not e['reason'].strip():
            raise ValueError(f'排除项缺少原因: {e["id"]}')
        excluded[e['id']] = e['reason']

    review_rows = csv_rows(review_dir / 'manifest.csv')
    review_ids = {r['id'] for r in review_rows}
    if set(excluded) - review_ids:
        raise ValueError(f'exclusions.csv 含未在审核清单中的 id: {sorted(set(excluded) - review_ids)}')

    initial_hashes = json.loads((review_dir / 'review_initial_hashes.json').read_text(encoding='utf-8'))

    records: list[dict] = []
    receipt_files: list[dict] = []
    updated_status_rows: list[dict] = []

    for r in review_rows:
        img_link = review_dir / r['image']
        if not img_link.is_file():
            raise FileNotFoundError(f'审核图片缺失: {img_link}')
        if digest(img_link) != r['image_sha256']:
            raise ValueError(f'审核图片 SHA-256 不符: {r["id"]}')

        local_src = Path(sources.localize(r['source_image']))
        if not local_src.is_file() or digest(local_src) != r['image_sha256']:
            raise ValueError(f'源图不可用或 SHA-256 不符: {r["id"]}')
        with Image.open(local_src) as im:
            w, h = ImageOps.exif_transpose(im).size

        jp = review_dir / r['annotation_json']
        jdata = json.loads(jp.read_text(encoding='utf-8'))
        if (jdata.get('imageWidth'), jdata.get('imageHeight')) != (w, h) or jdata.get('imagePath') != Path(r['image']).name:
            raise ValueError(f'标注尺寸或 imagePath 与图片不符: {r["id"]}')

        yolo_text = phone_json_to_yolo(jp)
        decision = decide_phone_review(r, yolo_text, excluded)
        jsha = digest(jp)
        receipt_files.append({
            'id': r['id'],
            'split': r['split'],
            'source': r['source'],
            'view': r['view'],
            'source_action': r['source_action'],
            'review_batch': r['review_batch'],
            'decision': decision,
            'json_sha256': jsha,
            'changed_from_initial': jsha != initial_hashes[r['id']],
            'saved_at': datetime.fromtimestamp(jp.stat().st_mtime).astimezone().isoformat(),
            'exclude_reason': excluded.get(r['id'], ''),
        })
        updated_status_rows.append({
            'id': r['id'],
            'split': r['split'],
            'review_batch': r['review_batch'],
            'source': r['source'],
            'source_action': r['source_action'],
            'source_behavior': r['source_behavior'],
            'decision': decision,
            'note': excluded.get(r['id'], ''),
        })

        if decision == 'positive':
            validate_phone_label(yolo_text, is_positive=True, image_label=r['id'])
            records.append({
                'id': r['id'],
                'source': r['source'],
                'role': 'incar_positive',
                'subject': r['subject'],
                'view': r['view'],
                'split': r['split'],
                'source_action': r['source_action'],
                'source_image': r['source_image'],
                'local_src': local_src,
                'image_sha256': r['image_sha256'],
                'label_text': yolo_text,
                'box_count': len([ln for ln in yolo_text.splitlines() if ln.strip()]),
                'review_json_src': jp,
            })

    # 2. Load COCO selection_v1.json (positives + expanded hard negatives)
    selection = json.loads(coco_sel_path.read_text(encoding='utf-8'))
    for item in selection['items']:
        split = 'train' if item['split'] == 'train2017' else 'val'
        rec_id = f"coco_{item['split']}_{item['coco_id']:012d}"
        role = item['role']
        is_pos = (role == 'positive')
        label_text = '\n'.join(item['yolo_lines']) + ('\n' if item['yolo_lines'] else '')
        validate_phone_label(label_text, is_positive=is_pos, image_label=rec_id)

        source_image = f"{coco_recorded}/{item['rel_path']}"
        local_src = coco_root / item['rel_path']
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
            'review_json_src': None,
        })

    # 3. Load and balance pure in-car backgrounds from train_targeted_round4
    incar_rows = csv_rows(incar_base / 'manifest.csv')
    bg_rows = [
        r for r in incar_rows
        if r['label_sha256'] == EMPTY_SHA256
        and r['annotation_classes'] == ''
        and r['split'] in ('train', 'val')
    ]
    mdad_tr_front_bg = select_balanced_backgrounds(
        [r for r in bg_rows if r['split'] == 'train' and r['source'] == '3mdad' and r['view'] == 'front'],
        target=args.mdad_front_bg,
        seed=args.seed,
        priority_actions=MDAD_PRIORITY_ACTIONS,
    )
    mdad_tr_side_bg = select_balanced_backgrounds(
        [r for r in bg_rows if r['split'] == 'train' and r['source'] == '3mdad' and r['view'] == 'side'],
        target=args.mdad_side_bg,
        seed=args.seed + 100,
        priority_actions=MDAD_PRIORITY_ACTIONS,
    )
    sf_tr_bg = select_balanced_backgrounds(
        [r for r in bg_rows if r['split'] == 'train' and r['source'] == 'statefarm'],
        target=args.sf_bg,
        seed=args.seed + 200,
    )
    mdad_val_bg = sorted(
        (r for r in bg_rows if r['split'] == 'val' and r['source'] == '3mdad'),
        key=lambda r: r['id'],
    )
    if len(mdad_val_bg) != 99:
        raise ValueError(f'3MDAD val 背景数量异常: {len(mdad_val_bg)} != 99')

    for r in mdad_tr_front_bg + mdad_tr_side_bg + sf_tr_bg + mdad_val_bg:
        local_src = Path(sources.localize(r['source_image']))
        if not local_src.is_file() or digest(local_src) != r['image_sha256']:
            raise ValueError(f'车内背景原图缺失或 SHA-256 不符: {r["id"]}')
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
            'review_json_src': None,
        })

    # 4. Anti-leakage checks BEFORE touching disk
    seen_split_ids: set[tuple[str, str]] = set()
    for rec in records:
        key = (rec['split'], rec['id'])
        if key in seen_split_ids:
            raise ValueError(f'同 split 内存在重复 id: {key}')
        seen_split_ids.add(key)

    mdad_review_rows = csv_rows(registry.path('mdad_review_v1') / 'manifest.csv')
    mdad_test_rows = [r for r in mdad_review_rows if r['source'] == '3mdad' and r['split'] == 'test']
    if not mdad_test_rows:
        raise ValueError('3MDAD test 清单为空，无法执行防泄漏核验')
    check_disjoint(records + mdad_test_rows)
    check_snapshot(registry.path('statefarm_base_1of8'))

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

    # 5. Materialize output dataset directory
    for sub in ('images/train', 'images/val', 'labels/train', 'labels/val', 'reviewed_json'):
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

        if rec['review_json_src'] is not None:
            shutil.copyfile(rec['review_json_src'], out / 'reviewed_json' / f"{rec['id']}.json")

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

    receipt = {
        'confirmation': args.confirmation,
        'captured_at': datetime.now().astimezone().isoformat(),
        'review_dataset': str(review_dir),
        'decisions': dict(sorted(Counter(f"{x['split']}/{x['review_batch']}/{x['decision']}" for x in receipt_files).items())),
        'changed_from_initial': dict(sorted(Counter(f"{x['review_batch']}/{x['changed_from_initial']}" for x in receipt_files).items())),
        'files': receipt_files,
    }
    write_json(out / 'human_review_receipt.json', receipt)
    write_json(review_dir / 'human_review_receipt.json', receipt)
    write_csv(review_dir / 'review_status.csv', updated_status_rows)

    counts = {
        f'{s}/{src}/{role}': c
        for (s, src, role), c in sorted(
            Counter((r['split'], r['source'], r['role']) for r in manifest_rows).items()
        )
    }
    boxes = {
        f'{s}/{role}': sum(int(r['box_count']) for r in manifest_rows if r['split'] == s and r['role'] == role)
        for s in ('train', 'val')
        for role in ('positive', 'incar_positive')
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
        'review_decisions': receipt['decisions'],
        'anti_leakage': {
            'train_val_disjoint_subjects_and_sha256': True,
            'statefarm_eval_snapshot_ok': True,
            'eval_drivers_excluded': sorted(EVAL_DRIVERS),
            'mdad_test_subjects_excluded': len(mdad_test_subjects),
            'mdad_test_images_checked': len(mdad_test_hashes),
            'statefarm_eval_images_checked': len(sf_eval_hashes),
            'external_benchmark_images_checked': ext_checked_count,
            'overlap_found': 0,
        },
        'sources': {
            'coco_selection': str(coco_sel_path),
            'incar_base': str(incar_base),
            'phone_tight_review': str(review_dir),
        },
    }
    write_json(out / 'summary.json', summary)
    manifest_sha = digest(out / 'manifest.csv')
    print(json.dumps({**summary, 'manifest_sha256': manifest_sha}, ensure_ascii=False, indent=2), flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
