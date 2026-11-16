"""Pick one display threshold for round 3 weights on val, then report test once at that threshold.

Rule fixed before looking: thresholds 0.20..0.60 step 0.05; score = localized texting hits +
localized calling hits - background false positives on val; ties -> higher threshold.
--val-only selects and writes val_choice.json without touching test.
--report-test reads val_choice.json and saved raw predictions (conf>=0.1) from a fixed-weight test run.
"""
import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from ultralytics import YOLO

from core.io import csv_rows, digest, write_json
from core.labels import NAMES
from core.paths import BASE
from core.registry import path as dataset
from evaluate_reviewed_holdout import ground_truth, image_level, image_status, load_reviewed, summarize

DATA = dataset('train_targeted_round3')
WEIGHTS = BASE / 'runs/multiview_targeted_round3_20261116_yolo11n/weights/best.pt'
TEST_RUN = BASE / 'evals/test_reviewed_eval_targeted_round3_20261116'
TEST_TAG = 'targeted_round3_e78'
TEST_REVIEW = dataset('mdad_test_review_baseline')
GRID = [round(0.2 + 0.05 * i, 2) for i in range(9)]
OUT = HERE / 'threshold_select'


def scored(rows, preds, threshold):
    """Summarize image-level hits and val selection score at one threshold."""
    out = [
        {**r, 'status': image_status(r['category'], r['gt'], [p for p in preds[r['id']] if p['confidence'] >= threshold])}
        for r in rows
    ]
    s = summarize(out)
    a = s['all']
    return s, a['texting']['localized_hit'] + a['calling']['localized_hit'] - a['background']['false_positive']


def run_val_select():
    """Select display threshold strictly on val and write val_choice.json."""
    choice_path = OUT / 'val_choice.json'
    if choice_path.exists():
        raise SystemExit('val_choice.json exists; refusing overwrite')
    rows = []
    for r in csv_rows(DATA / 'manifest.csv'):
        if r['split'] == 'val':
            gt = ground_truth((DATA / r['label']).read_text())
            classes = sorted({NAMES[c] for c, _ in gt})
            rows.append({
                **r,
                'path': str((DATA / r['image']).resolve()),
                'gt': gt,
                'category': 'positive' if gt else 'background',
                'gt_class': classes[0] if len(classes) == 1 else 'mixed' if classes else '',
            })
    preds = image_level(YOLO(str(WEIGHTS)), rows)
    val = {t: scored(rows, preds, t) for t in GRID}
    chosen = max(GRID, key=lambda t: (val[t][1], t))
    OUT.mkdir(exist_ok=True)
    write_json(choice_path, {
        'rule': __doc__.strip(),
        'weights': str(WEIGHTS),
        'weights_sha256': digest(WEIGHTS),
        'chosen_threshold': chosen,
        'val': {str(t): {'score': v[1], 'summary': v[0]} for t, v in val.items()},
    })
    for t in GRID:
        a = val[t][0]['all']
        print(
            'val', t,
            'score', val[t][1],
            'tex', a['texting']['localized_hit'],
            'call', a['calling']['localized_hit'],
            'fp', a['background']['false_positive'],
        )
    print('chosen', chosen)


def run_report_test():
    """Report held-out test once using already-chosen val threshold and saved raw predictions."""
    choice_path = OUT / 'val_choice.json'
    report_path = OUT / 'test_at_chosen.json'
    if not choice_path.is_file():
        raise SystemExit('Run --val-only first to write val_choice.json')
    if report_path.exists():
        raise SystemExit('test_at_chosen.json exists; refusing overwrite')

    val_choice = json.loads(choice_path.read_text(encoding='utf-8'))
    chosen = val_choice['chosen_threshold']
    test_preds = json.loads((TEST_RUN / f'{TEST_TAG}_raw_predictions.json').read_text(encoding='utf-8'))
    summary = json.loads((TEST_RUN / 'summary.json').read_text(encoding='utf-8'))
    if summary['models'][TEST_TAG]['weights_sha256'] != digest(WEIGHTS):
        raise ValueError('Saved test predictions are from different weights')
    if val_choice['weights_sha256'] != digest(WEIGHTS):
        raise ValueError('val_choice.json weights_sha256 does not match current WEIGHTS')

    excluded = {e['id']: e['reason'] for e in csv_rows(TEST_REVIEW / 'exclusions.csv')}
    test_rows = [
        r for r in load_reviewed('test', json.loads((TEST_REVIEW / 'baseline.json').read_text())['files'], excluded)
        if r['category'] != 'exclude'
    ]
    test = {str(t): scored(test_rows, test_preds, t)[0] for t in (0.5, chosen)}
    write_json(report_path, {
        'chosen_on_val': chosen,
        'weights_sha256': digest(WEIGHTS),
        'test': test,
        'note': 'test reported once after choice; not used for selection',
    })
    for t, s in test.items():
        print(
            'test', t,
            {v: (s[v]['texting']['localized_hit'], s[v]['calling']['localized_hit'],
                 s[v]['background']['false_positive'], s[v]['not_visible']['fired'])
             for v in ('all', 'front', 'side')},
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--val-only', action='store_true', help='Select threshold on val only')
    group.add_argument('--report-test', action='store_true', help='Report test once at val-chosen threshold')
    args = parser.parse_args()
    if args.val_only:
        run_val_select()
    else:
        run_report_test()


if __name__ == '__main__':
    main()
