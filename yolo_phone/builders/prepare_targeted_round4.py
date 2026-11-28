#!/usr/bin/env python3
"""Round-4 targeted 3MDAD visible-positive candidates to rebalance Rounds 2-3 hard negatives.

Selects train-only 3MDAD frames from AC5/AC6 (texting) and AC7/AC8 (calling) across all 35
train subjects, using the current model (e78) to prioritize borderline-confidence visible frames
and filter out physically occluded frames in front AC6 / side AC8.
Val and test subjects are never read. Nothing is auto-accepted; output requires human review.
"""
import argparse
import json
import sys
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[1]
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from core import config
from core.io import csv_rows, digest, write_csv, write_json
from core.labels import NAMES, POSITIVE
from core.registry import path as dataset
from core.sources import localize
from core.splits import check_disjoint
from builders.prepare_targeted_round import proposals

INVENTORY = dataset('mdad_selection_v1') / 'source_inventory_3mdad.csv'
EARLIER = [
    dataset('mdad_review_v1'),
    dataset('targeted_round2_review'),
    dataset('targeted_round3_review'),
]
TRAIN = dataset('train_targeted_round3')
BATCH = 280

# (view, source_action, target_per_subject, min_conf, strict_visible)
PLAN = [
    ('front', 'AC5', 2, 0.20, False),
    ('side', 'AC5', 2, 0.20, False),
    ('side', 'AC6', 2, 0.20, False),
    ('front', 'AC6', 1, 0.25, True),
    ('front', 'AC7', 2, 0.20, False),
    ('front', 'AC8', 2, 0.20, False),
    ('side', 'AC7', 2, 0.20, False),
    ('side', 'AC8', 2, 0.25, True),
]


def _class_conf(box_list, expected_cls):
    return max((p['confidence'] for p in box_list if p['class_id'] == expected_cls), default=0.0)


def pick_group_frames(seq, scores_by_image, expected_cls, count, min_conf, strict_visible,
                      min_gap=15, fallback_conf=0.20, high_conf=0.70):
    """Pick up to `count` visible positive frames for one (view, action, subject).

    Prefers up to one borderline frame in [min_conf, high_conf) to reinforce the recall-confidence
    curve, then fills remaining quota with temporally spread visible frames (min_gap apart).
    """
    seq = sorted(seq, key=lambda r: int(r['frame']))
    scored = [(r, _class_conf(scores_by_image.get(r['source_image'], []), expected_cls)) for r in seq]
    picked = []

    def far_enough(frame):
        return all(abs(frame - int(p['frame'])) >= min_gap for p in picked)

    # 1. Borderline visible candidate first (prefer >= max(min_conf, 0.25) before fallback_conf).
    prefer_conf = max(min_conf, 0.25)
    borderline = [
        (0 if c >= prefer_conf else 1, c, int(r['frame']), r)
        for r, c in scored
        if fallback_conf <= c < high_conf
    ]
    borderline.sort(key=lambda item: (item[0], item[1], item[2]))
    for _, _, frame, r in borderline:
        if len(picked) < count and far_enough(frame):
            picked.append(r)
            break

    # 2. Temporal spread across remaining eligible visible frames.
    tiers = [[r for r, c in scored if c >= min_conf]]
    if fallback_conf < min_conf:
        tiers.append([r for r, c in scored if c >= fallback_conf])
    if not strict_visible:
        tiers.append([r for r, _ in scored])

    for pool in tiers:
        if len(picked) >= count or not pool:
            continue
        need = count - len(picked)
        for i in range(need):
            if len(picked) >= count:
                break
            target = int(pool[min(len(pool) - 1, int((i + 0.5) * len(pool) / need))]['frame'])
            for cand in sorted(pool, key=lambda r: (abs(int(r['frame']) - target), int(r['frame']))):
                if cand not in picked and far_enough(int(cand['frame'])):
                    picked.append(cand)
                    break

    return sorted(picked, key=lambda r: int(r['frame']))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--min-gap', type=int, default=15)
    args = parser.parse_args()

    out = args.output.resolve()
    if out.exists():
        raise ValueError('Output exists; refusing overwrite')

    weights = config.weights_path(verify=True)
    threshold = config.confidence()
    weights_hash = digest(weights)

    from ultralytics import YOLO
    model = YOLO(str(weights))
    if model.names != NAMES:
        raise ValueError('Model class mapping differs from project mapping')

    train_rows = csv_rows(TRAIN / 'manifest.csv')
    taken = {r['image_sha256'] for d in EARLIER for r in csv_rows(d / 'manifest.csv')}
    taken |= {r['image_sha256'] for r in train_rows}
    existing_ids = {r['id'] for r in train_rows}

    pool = [
        r for r in csv_rows(INVENTORY)
        if r['split'] == 'train'
        and r['source_action'] in ('AC5', 'AC6', 'AC7', 'AC8')
        and r['image_sha256'] not in taken
    ]

    out.mkdir(parents=True)
    write_json(out / 'BUILDING.json', {
        'status': 'mining_in_progress',
        'started': datetime.now().astimezone().isoformat(),
    })

    pos_scores = proposals(model, pool, 0.1)

    by_group = defaultdict(list)
    for r in pool:
        by_group[(r['view'], r['source_action'], r['subject'])].append(r)

    subjects = sorted({r['subject'] for r in pool}, key=lambda s: int(s[1:]))
    selected = []
    group_counts = Counter()

    for view, action, target_per_subj, min_conf, strict_visible in PLAN:
        action_num = int(action[2:])
        behavior = POSITIVE[action_num]
        expected_cls = 0 if behavior == 'texting' else 1
        for subj in subjects:
            seq = by_group.get((view, action, subj), [])
            picks = pick_group_frames(
                seq, pos_scores, expected_cls, target_per_subj,
                min_conf=min_conf, strict_visible=strict_visible,
                min_gap=args.min_gap, fallback_conf=threshold,
            )
            for r in picks:
                cls_conf = _class_conf(pos_scores[r['source_image']], expected_cls)
                band = 'borderline' if cls_conf < 0.70 else 'high_conf'
                selected.append({
                    **r,
                    'kind': 'hard_positive',
                    'expected_behavior': behavior,
                    'note': f'e78 {behavior} {cls_conf:.2f} ({band})',
                })
                group_counts[(view, action, band)] += 1

    rows = []
    for behavior, prefix in (('texting', 'pos_texting'), ('calling', 'pos_calling')):
        chosen = sorted(
            (r for r in selected if r['expected_behavior'] == behavior),
            key=lambda r: (r['view'], r['source_action'], int(r['subject'][1:]), int(r['frame'])),
        )
        for n, r in enumerate(chosen):
            batch = f'{prefix}_{n // BATCH + 1:02d}'
            stem = f"md_{Path(r['source_image']).stem}"
            if stem in existing_ids:
                raise ValueError(f'Duplicate id against base train: {stem}')
            folder = out / 'review' / 'train' / batch
            folder.mkdir(parents=True, exist_ok=True)
            (folder / f'{stem}.jpg').symlink_to(localize(r['source_image']))
            if digest(folder / f'{stem}.jpg') != r['image_sha256']:
                raise ValueError(f'Source checksum mismatch: {stem}')

            shapes = []
            for p in pos_scores[r['source_image']]:
                if p['confidence'] < threshold:
                    continue
                x1, y1, x2, y2 = p['xyxy']
                shapes.append({
                    'label': NAMES[p['class_id']],
                    'shape_type': 'rectangle',
                    'points': [[x1, y1], [x2, y1], [x2, y2], [x1, y2]],
                    'group_id': None,
                    'flags': {},
                    'score': p['confidence'],
                    'description': f'MODEL PROPOSAL (e78, conf>={threshold:.2f}) — verify or adjust',
                })

            write_json(folder / f'{stem}.json', {
                'version': '4.1.0',
                'flags': {},
                'checked': False,
                'shapes': shapes,
                'imagePath': f'{stem}.jpg',
                'imageData': None,
                'imageHeight': 480,
                'imageWidth': 640,
                'description': f'Visible positive rebalance ({r["note"]}). Verify/adjust box; delete all boxes if phone is not visible.',
            })
            rows.append({
                'id': stem,
                'source': '3mdad',
                'subject': r['subject'],
                'view': r['view'],
                'split': 'train',
                'source_action': r['source_action'],
                'frame': r['frame'],
                'source_behavior': r['source_behavior'],
                'source_image': r['source_image'],
                'image_sha256': r['image_sha256'],
                'image': str((folder / f'{stem}.jpg').relative_to(out)),
                'annotation_json': str((folder / f'{stem}.json').relative_to(out)),
                'kind': r['kind'],
                'review_batch': batch,
                'prefill_boxes': len(shapes),
                'note': r['note'],
            })

    old = train_rows + [r for r in csv_rows(EARLIER[0] / 'manifest.csv') if r['split'] == 'test']
    check_disjoint(old + rows)
    if any(r['split'] != 'train' for r in rows) or ({r['image_sha256'] for r in rows} & taken):
        raise ValueError('Non-train or previously selected frame selected')

    write_csv(out / 'manifest.csv', rows)
    write_csv(out / 'review_status.csv', [
        {
            'id': r['id'],
            'split': r['split'],
            'review_batch': r['review_batch'],
            'kind': r['kind'],
            'source_behavior': r['source_behavior'],
            'decision': 'pending',
            'note': '',
        }
        for r in rows
    ])
    (out / 'exclusions.csv').write_text('id,reason\n', encoding='utf-8')
    write_json(out / 'review_initial_hashes.json', {r['id']: digest(out / r['annotation_json']) for r in rows})
    with (out / 'mining_scores.jsonl').open('w', encoding='utf-8') as f:
        for r in pool:
            f.write(json.dumps({
                'source_image': r['source_image'],
                'subject': r['subject'],
                'view': r['view'],
                'source_action': r['source_action'],
                'proposals': pos_scores[r['source_image']],
            }) + '\n')

    summary = {
        'status': 'awaiting_human_review_not_training_ready',
        'created': datetime.now().astimezone().isoformat(),
        'weights': str(weights),
        'weights_sha256': weights_hash,
        'imgsz': 640,
        'prefill_threshold': threshold,
        'pool_train_ac5_ac8': len(pool),
        'plan': [
            {'view': v, 'action': a, 'per_subject': n, 'min_conf': mc, 'strict_visible': sv}
            for v, a, n, mc, sv in PLAN
        ],
        'min_frame_gap': args.min_gap,
        'selected_total': len(rows),
        'counts_by_batch': dict(sorted(Counter(r['review_batch'] for r in rows).items())),
        'counts_by_action_view_band': {
            f'{v}/{a}/{b}': cnt for (v, a, b), cnt in sorted(group_counts.items())
        },
        'prefilled_images': sum(1 for r in rows if r['prefill_boxes'] > 0),
        'excluded_already_selected_frames': len(taken),
        'subjects_read': 'train only (val and test not read)',
        'leakage_checks': 'subject and SHA-256 disjoint vs current train/val and 3MDAD test',
        'auto_accepted': 0,
    }
    write_json(out / 'summary.json', summary)
    if digest(weights) != weights_hash:
        raise ValueError('Weights changed during selection')
    (out / 'BUILDING.json').unlink()
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == '__main__':
    main()
