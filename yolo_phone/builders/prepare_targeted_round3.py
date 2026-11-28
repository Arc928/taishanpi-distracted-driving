#!/usr/bin/env python3
"""Round-3 targeted 3MDAD review candidates, mined with the current site model; nothing is auto-accepted.

Hard positives: front AC6 train frames that the current model misses (no texting box at the
current threshold), spread over time per subject. Many of them will not show the phone; the
reviewer leaves those empty and they are excluded, never used as background.
Hard negatives: train AC12/14/15/16 (hand-near-face actions, both views) frames where the current
model fires at the current threshold.
Only 3MDAD train subjects are read: val stays unchanged so new and old weights stay comparable,
and test subjects are never read. Frames selected in earlier rounds are excluded.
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
from core.labels import NAMES
from core.registry import path as dataset
from core.sources import localize
from core.splits import check_disjoint
from builders.prepare_targeted_round import pick_negatives, proposals

INVENTORY = dataset('mdad_selection_v1')/'source_inventory_3mdad.csv'
EARLIER = [dataset('mdad_review_v1'), dataset('targeted_round2_review')]
TRAIN = dataset('train_targeted_round2')
NEG_ACTIONS = ('AC12', 'AC14', 'AC15', 'AC16')
BATCH = 250


def spread(frames, count, min_gap):
    """frames: [(frame, ...)]. Pick up to `count` spread over time, at least `min_gap` frames apart."""
    frames = sorted(frames, key=lambda x: x[0])
    picks = []
    for i in range(min(count, len(frames))):
        target = frames[min(len(frames)-1, int((i+.5)*len(frames)/count))][0]
        for cand in sorted(frames, key=lambda x: (abs(x[0]-target), x[0])):
            if all(abs(cand[0]-p[0]) >= min_gap for p in picks):
                picks.append(cand)
                break
    return sorted(picks, key=lambda x: x[0])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--positives-per-subject', type=int, default=6)
    parser.add_argument('--negative-cap', type=int, default=400)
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
    taken = {r['image_sha256'] for d in EARLIER for r in csv_rows(d/'manifest.csv')}
    taken |= {r['image_sha256'] for r in csv_rows(TRAIN/'manifest.csv')}
    pool = [r for r in csv_rows(INVENTORY) if r['split'] == 'train' and r['image_sha256'] not in taken]
    pos_pool = [r for r in pool if r['view'] == 'front' and r['source_action'] == 'AC6']
    neg_pool = [r for r in pool if r['source_action'] in NEG_ACTIONS]
    out.mkdir(parents=True)
    write_json(out/'BUILDING.json', {'status': 'mining_in_progress', 'started': datetime.now().astimezone().isoformat()})

    pos_scores = proposals(model, pos_pool, .1)
    missed = defaultdict(list)
    for r in pos_pool:
        top = max((p['confidence'] for p in pos_scores[r['source_image']] if p['class_id'] == 0), default=0)
        if top < threshold:
            missed[r['subject']].append((int(r['frame']), top, r))
    selected = []
    for subject, frames in sorted(missed.items(), key=lambda x: int(x[0][1:])):
        for frame, top, r in spread(frames, args.positives_per_subject, 10):
            selected.append({**r, 'kind': 'hard_positive', 'note': f'e52 top texting {top:.2f} (< {threshold})'})

    neg_scores = proposals(model, neg_pool, .25)
    scores = defaultdict(list)
    for r in neg_pool:
        top = max((p['confidence'] for p in neg_scores[r['source_image']]), default=0)
        if top >= threshold:
            scores[(r['subject'], r['view'], r['source_action'])].append((top, int(r['frame']), r))
    for group, conf, frame, r in pick_negatives(scores, 3, args.negative_cap, 15):
        best = max(neg_scores[r['source_image']], key=lambda p: p['confidence'])
        selected.append({**r, 'kind': 'hard_negative',
                         'note': f'e52 fired {NAMES[best["class_id"]]} {best["confidence"]:.2f} at {[round(v) for v in best["xyxy"]]}'})

    rows = []
    for kind, prefix in (('hard_positive', 'hardpos'), ('hard_negative', 'hardneg')):
        chosen = sorted((r for r in selected if r['kind'] == kind),
                        key=lambda r: (r['view'], r['source_action'], int(r['subject'][1:]), int(r['frame'])))
        for n, r in enumerate(chosen):
            batch = f'{prefix}_{n//BATCH+1:02d}'
            stem = f"md_{Path(r['source_image']).stem}"
            folder = out/'review'/'train'/batch
            folder.mkdir(parents=True, exist_ok=True)
            (folder/f'{stem}.jpg').symlink_to(localize(r['source_image']))
            if digest(folder/f'{stem}.jpg') != r['image_sha256']:
                raise ValueError(f'Source checksum mismatch: {stem}')
            shapes = []
            if kind == 'hard_positive':
                for p in pos_scores[r['source_image']]:
                    x1, y1, x2, y2 = p['xyxy']
                    shapes.append({'label': NAMES[p['class_id']], 'shape_type': 'rectangle',
                                   'points': [[x1, y1], [x2, y1], [x2, y2], [x1, y2]],
                                   'group_id': None, 'flags': {}, 'score': p['confidence'],
                                   'description': 'MODEL PROPOSAL (conf>=0.1, low on purpose) — verify or delete'})
            description = {'hard_positive': 'Front AC6 frame the model missed. Box only if the phone is visible; empty = not visible, excluded.',
                           'hard_negative': 'Hard negative: the model fired here ('+r['note']+'). Box only if the driver really uses a phone.'}[kind]
            write_json(folder/f'{stem}.json', {'version': '4.1.0', 'flags': {}, 'checked': False, 'shapes': shapes,
                       'imagePath': f'{stem}.jpg', 'imageData': None, 'imageHeight': 480, 'imageWidth': 640,
                       'description': description})
            rows.append({'id': stem, 'source': '3mdad', 'subject': r['subject'], 'view': r['view'], 'split': 'train',
                         'source_action': r['source_action'], 'frame': r['frame'], 'source_behavior': r['source_behavior'],
                         'source_image': r['source_image'], 'image_sha256': r['image_sha256'],
                         'image': str((folder/f'{stem}.jpg').relative_to(out)),
                         'annotation_json': str((folder/f'{stem}.json').relative_to(out)),
                         'kind': kind, 'review_batch': batch, 'prefill_boxes': len(shapes), 'note': r['note']})

    old = csv_rows(TRAIN/'manifest.csv') + [r for r in csv_rows(EARLIER[0]/'manifest.csv') if r['split'] == 'test']
    check_disjoint(old + rows)
    if any(r['split'] != 'train' for r in rows) or {r['image_sha256'] for r in rows} & taken:
        raise ValueError('Non-train or previously selected frame selected')
    write_csv(out/'manifest.csv', rows)
    write_csv(out/'review_status.csv', [{'id': r['id'], 'split': r['split'], 'review_batch': r['review_batch'], 'kind': r['kind'],
               'source_behavior': r['source_behavior'], 'decision': 'pending', 'note': ''} for r in rows])
    (out/'exclusions.csv').write_text('id,reason\n', encoding='utf-8')
    write_json(out/'review_initial_hashes.json', {r['id']: digest(out/r['annotation_json']) for r in rows})
    with (out/'mining_scores.jsonl').open('w') as f:
        for r, sc in [(r, pos_scores) for r in pos_pool] + [(r, neg_scores) for r in neg_pool]:
            f.write(json.dumps({'source_image': r['source_image'], 'subject': r['subject'], 'view': r['view'],
                                'source_action': r['source_action'], 'proposals': sc[r['source_image']]})+'\n')
    summary = {'status': 'awaiting_human_review_not_training_ready', 'created': datetime.now().astimezone().isoformat(),
               'weights': str(weights), 'weights_sha256': weights_hash, 'imgsz': 640, 'threshold': threshold,
               'positive_pool_front_ac6_train': len(pos_pool),
               'positive_missed_at_threshold': sum(len(v) for v in missed.values()),
               'positive_missed_by_subject': {k: len(v) for k, v in sorted(missed.items(), key=lambda x: int(x[0][1:]))},
               'positives_per_subject_max': args.positives_per_subject, 'positive_min_frame_gap': 10,
               'negative_pool_frames': len(neg_pool),
               'negative_frames_firing': sum(len(v) for v in scores.values()),
               'negative_firing_by_action_view': dict(sorted(Counter(f'{k[2]}/{k[1]}' for k, v in scores.items() for _ in v).items())),
               'negative_cap': args.negative_cap, 'negatives_per_group_max': 3, 'negative_min_frame_gap': 15,
               'counts': {'/'.join(k): v for k, v in sorted(Counter((r['kind'], r['review_batch']) for r in rows).items())},
               'prefill': 'hard positives only, all model proposals conf>=0.1; negatives not prefilled',
               'excluded_already_selected_frames': len(taken), 'subjects_read': 'train only (val and test not read)',
               'leakage_checks': 'subject and SHA-256 disjoint vs current train/val and 3MDAD test', 'auto_accepted': 0}
    write_json(out/'summary.json', summary)
    if digest(weights) != weights_hash:
        raise ValueError('Weights changed during selection')
    (out/'BUILDING.json').unlink()
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == '__main__':
    main()
