"""Safety checks for split leakage and review-gated detection-label export."""
import json
import tempfile
import unittest
from collections import Counter
from pathlib import Path

from core.labels import phone_json_to_yolo
from core.metrics import categorize, image_status
from builders.export_multiview import review_label
from builders.export_phone_v1 import decide_phone_review, select_balanced_backgrounds
from builders.prepare_phone_tight_review import (
    merge_phone_proposals,
    pick_train_cell_rows,
    pick_val_cell_rows,
    roi_crop_box,
)
from builders.prepare_targeted_round import pick_negatives
from builders.prepare_targeted_round4 import pick_group_frames
from core.splits import check_disjoint, select_frames, split_subjects


class DatasetSafetyTests(unittest.TestCase):
    def test_subject_split_is_reproducible_and_complete(self):
        subjects = {f'S{i}' for i in range(1,51)}
        a = split_subjects(subjects)
        self.assertEqual(a,split_subjects(reversed(sorted(subjects))))
        self.assertEqual(Counter(a.values()),{'train':35,'val':5,'test':10})

    def test_sampling_uses_numeric_temporal_order(self):
        frames = [{'frame':n} for n in (100,2,1,10,50,20)]
        self.assertEqual([r['frame'] for r in select_frames(frames,3)],[2,20,100])

    def test_different_views_cannot_cross_split(self):
        rows = [dict(source='3mdad',subject='S1',split='train',image_sha256='a'),
                dict(source='3mdad',subject='S1',split='val',image_sha256='b')]
        with self.assertRaisesRegex(ValueError,'Subject'):
            check_disjoint(rows)

    def test_duplicate_pixels_cannot_cross_split(self):
        rows = [dict(source='3mdad',subject='S1',split='train',image_sha256='same'),
                dict(source='3mdad',subject='S2',split='test',image_sha256='same')]
        with self.assertRaisesRegex(ValueError,'Identical'):
            check_disjoint(rows)

    def test_statefarm_eval_driver_is_forbidden_in_training(self):
        with self.assertRaisesRegex(ValueError,'evaluation-driver'):
            check_disjoint([dict(source='statefarm',subject='p016',split='train',image_sha256='a')])

    def review(self, behavior, decision, shapes):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/'example.json'
            path.write_text(json.dumps({'imageWidth':640,'imageHeight':480,
                                        'imagePath':'example.jpg','shapes':shapes}))
            return review_label({'id':'example','image':'example.jpg','source_behavior':behavior},decision,path)

    def test_missed_positive_cannot_become_background(self):
        for behavior in ('texting','calling'):
            with self.assertRaises(ValueError):
                self.review(behavior,'background',[])
            with self.assertRaises(ValueError):
                self.review(behavior,'positive',[])

    def test_reviewed_background_can_export_empty_label(self):
        self.assertEqual(self.review('background_candidate','background',[]),'')

    def test_human_can_correct_weak_class_without_changing_class_ids(self):
        shapes = [{'shape_type':'rectangle','label':'texting','points':[[100,100],[200,200]]}]
        self.assertTrue(self.review('calling','positive',shapes).startswith('0 '))

    def test_unknown_class_and_invalid_boxes_rejected(self):
        for label, points in [('phone',[[0,0],[10,10]]),('calling',[[0,0],[650,480]])]:
            with self.assertRaises(ValueError):
                self.review('calling','positive',[{'shape_type':'rectangle','label':label,'points':points}])

    def test_empty_source_positive_is_not_visible_not_background(self):
        box = [(0,[10,10,50,50])]
        self.assertEqual(categorize({'id':'a','source_behavior':'texting'},[],{}),'not_visible')
        self.assertEqual(categorize({'id':'a','source_behavior':'background_candidate'},[],{}),'background')
        self.assertEqual(categorize({'id':'a','source_behavior':'background_candidate'},box,{}),'positive')
        self.assertEqual(categorize({'id':'a','source_behavior':'texting'},box,{'a':'blurred'}),'exclude')

    def test_holdout_hit_requires_class_and_location(self):
        gt = [(0,[100,100,200,200])]
        pred = lambda c,xy: [{'class_id':c,'confidence':.9,'xyxy':xy}]
        self.assertEqual(image_status('positive',gt,pred(0,[105,105,205,205])),'localized_hit')
        self.assertEqual(image_status('positive',gt,pred(0,[300,300,400,400])),'class_hit_poor_box')
        self.assertEqual(image_status('positive',gt,pred(1,[100,100,200,200])),'wrong_class_only')
        self.assertEqual(image_status('positive',gt,[]),'missed')
        self.assertEqual(image_status('background',[],pred(1,[0,0,9,9])),'false_positive')

    def test_hard_negatives_spread_over_groups_before_second_picks(self):
        scores = {'a':[(.9,1,'a1'),(.8,5,'a2'),(.7,40,'a3')],'b':[(.6,1,'b1')],'c':[(.55,1,'c1')]}
        picks = pick_negatives(scores,2,4,15)
        self.assertEqual([p[3] for p in picks],['a1','b1','c1','a3'])
        self.assertEqual(len(pick_negatives(scores,2,2,15)),2)

    def test_round4_positive_picker_prefers_borderline_respects_gap_and_strict_filter(self):
        seq = [{'source_image': f'img{f}', 'frame': str(f)} for f in (1, 10, 20, 50, 100)]
        scores = {
            'img1': [{'class_id': 0, 'confidence': 0.90}],
            'img10': [{'class_id': 0, 'confidence': 0.35}],
            'img20': [{'class_id': 0, 'confidence': 0.85}],
            'img50': [{'class_id': 0, 'confidence': 0.88}],
            'img100': [{'class_id': 1, 'confidence': 0.95}],  # wrong class only
        }
        # High-visibility group: picks borderline img10, skips img1/img20 (<15 gap), picks img50
        picks = pick_group_frames(seq, scores, expected_cls=0, count=2, min_conf=0.20, strict_visible=False, min_gap=15)
        self.assertEqual([int(r['frame']) for r in picks], [10, 50])

        # Strict-visible group: skips frames below fallback_conf (0.20) even if fewer than count
        strict_seq = [{'source_image': f's{f}', 'frame': str(f)} for f in (1, 30, 60)]
        strict_scores = {
            's1': [{'class_id': 1, 'confidence': 0.12}],
            's30': [{'class_id': 1, 'confidence': 0.28}],
            's60': [{'class_id': 1, 'confidence': 0.10}],
        }
        strict_picks = pick_group_frames(strict_seq, strict_scores, expected_cls=1, count=2, min_conf=0.25, strict_visible=True, min_gap=15)
        self.assertEqual([int(r['frame']) for r in strict_picks], [30])

    def test_phone_json_to_yolo_validates_single_phone_class(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            valid = root / 'ok.json'
            valid.write_text(json.dumps({
                'imageWidth': 640, 'imageHeight': 480, 'imagePath': 'ok.jpg',
                'shapes': [{'shape_type': 'rectangle', 'label': 'phone', 'points': [[64, 96], [192, 240]]}],
            }))
            self.assertEqual(phone_json_to_yolo(valid), '0 0.200000 0.350000 0.200000 0.300000\n')

            empty = root / 'empty.json'
            empty.write_text(json.dumps({'imageWidth': 640, 'imageHeight': 480, 'imagePath': 'e.jpg', 'shapes': []}))
            self.assertEqual(phone_json_to_yolo(empty), '')

            for idx, shapes in enumerate([
                [{'shape_type': 'rectangle', 'label': 'texting', 'points': [[10, 10], [40, 40]]}],
                [{'shape_type': 'polygon', 'label': 'phone', 'points': [[10, 10], [40, 10], [40, 40]]}],
                [{'shape_type': 'rectangle', 'label': 'phone', 'points': [[-1, 10], [40, 40]]}],
                [{'shape_type': 'rectangle', 'label': 'phone', 'points': [[10, 10], [650, 40]]}],
            ]):
                bad = root / f'bad_{idx}.json'
                bad.write_text(json.dumps({'imageWidth': 640, 'imageHeight': 480, 'imagePath': 'b.jpg', 'shapes': shapes}))
                with self.assertRaises(ValueError):
                    phone_json_to_yolo(bad)

    def test_phone_tight_roi_and_proposal_merge(self):
        self.assertEqual(roi_crop_box([100, 100, 140, 160], 640, 480, scale=2.0, min_side=180.0), (30, 40, 210, 220))
        self.assertEqual(roi_crop_box([10, 10, 50, 50], 640, 480, scale=2.0, min_side=180.0), (0, 0, 120, 120))

        gt_boxes = [[100.0, 100.0, 220.0, 240.0]]
        full_preds = [
            {'xyxy': [120, 130, 160, 180], 'confidence': 0.35, 'origin': 'full'},
            {'xyxy': [400, 300, 450, 380], 'confidence': 0.90, 'origin': 'full'},  # outside gt_box + margin
            {'xyxy': [120, 130, 122, 160], 'confidence': 0.95, 'origin': 'full'},  # <4px width degenerate
        ]
        roi_preds = [
            {'xyxy': [118, 128, 162, 182], 'confidence': 0.62, 'origin': 'roi'},   # overlaps full pred -> wins NMS
            {'xyxy': [180, 190, 210, 230], 'confidence': 0.25, 'origin': 'roi'},   # capped to len(gt_boxes)==1
        ]
        merged = merge_phone_proposals(gt_boxes, full_preds, roi_preds, 640, 480, margin=12.0, iou_thr=0.5)
        self.assertEqual(len(merged), 1)
        self.assertAlmostEqual(merged[0]['confidence'], 0.62)
        self.assertEqual(merged[0]['origin'], 'roi')

    def test_phone_tight_train_and_val_pickers(self):
        rows = [{'id': f'md_RGB2_SUB1ACT5F{f}'} for f in (100, 2, 10, 50, 20)]
        scores = {
            'md_RGB2_SUB1ACT5F100': 0.85,  # easy
            'md_RGB2_SUB1ACT5F2': 0.00,    # missed
            'md_RGB2_SUB1ACT5F10': 0.42,   # borderline
            'md_RGB2_SUB1ACT5F50': 0.20,   # borderline (lowest)
            'md_RGB2_SUB1ACT5F20': 0.05,   # missed
        }
        one = pick_train_cell_rows(rows, scores, count=1, seed=42)
        self.assertEqual([r['id'] for r in one], ['md_RGB2_SUB1ACT5F50'])

        two = pick_train_cell_rows(rows, scores, count=2, seed=42)
        self.assertEqual(len(two), 2)
        self.assertEqual(two[0]['id'], 'md_RGB2_SUB1ACT5F50')
        self.assertIn(two[1]['id'], {'md_RGB2_SUB1ACT5F2', 'md_RGB2_SUB1ACT5F20'})
        self.assertEqual(two, pick_train_cell_rows(list(reversed(rows)), scores, count=2, seed=42))

        val_picks = pick_val_cell_rows(rows, count=2)
        self.assertEqual([r['id'] for r in val_picks], ['md_RGB2_SUB1ACT5F10', 'md_RGB2_SUB1ACT5F50'])

    def test_phone_review_empty_positive_is_excluded_not_background(self):
        self.assertEqual(decide_phone_review({'id': 'a'}, '0 0.5 0.5 0.1 0.2\n', {}), 'positive')
        self.assertEqual(decide_phone_review({'id': 'a'}, '', {}), 'exclude')
        self.assertEqual(decide_phone_review({'id': 'a'}, '0 0.5 0.5 0.1 0.2\n', {'a': 'blurry'}), 'exclude')

    def test_balanced_background_selector_spreads_groups_and_prioritizes(self):
        rows = []
        for subj in ('S1', 'S2', 'S3'):
            for act in ('AC1', 'AC12', 'AC14'):
                for k in range(3):
                    rows.append({'id': f'{subj}_{act}_{k}', 'view': 'front', 'subject': subj, 'source_action': act})
        picked = select_balanced_backgrounds(rows, target=6, seed=42, priority_actions={'AC12', 'AC14'})
        self.assertEqual(len(picked), 6)
        self.assertEqual(len({r['id'] for r in picked}), 6)
        # All 6 priority groups (3 subjects * 2 priority actions) must be picked before AC1
        self.assertTrue(all(r['source_action'] in ('AC12', 'AC14') for r in picked))
        self.assertEqual(Counter(r['subject'] for r in picked), {'S1': 2, 'S2': 2, 'S3': 2})
        # Deterministic across input order
        self.assertEqual(
            [r['id'] for r in picked],
            [r['id'] for r in select_balanced_backgrounds(list(reversed(rows)), target=6, seed=42, priority_actions={'AC12', 'AC14'})],
        )


if __name__ == '__main__':
    unittest.main()
