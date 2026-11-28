"""Unit tests for core.scenario_c geometry classification and pose overlay helpers."""
import unittest
from types import SimpleNamespace

from core.scenario_c import (
    boxes_overlap,
    classify_phones_with_pose,
    extract_primary_person,
    person_overlay,
    phone_class_id,
)


class _Tensor:
    def __init__(self, data):
        self._data = data

    def cpu(self):
        return self

    def tolist(self):
        return self._data


class _Boxes:
    def __init__(self, xyxy, conf):
        self.xyxy = _Tensor(xyxy)
        self.conf = _Tensor(conf)

    def __len__(self):
        return len(self.xyxy._data)


class _Keypoints:
    def __init__(self, xy, conf):
        self.xy = _Tensor(xy)
        self.conf = _Tensor(conf)


def _pose_result(boxes, confs, kps_xy=None, kps_conf=None):
    return SimpleNamespace(
        boxes=_Boxes(boxes, confs) if boxes is not None else None,
        keypoints=_Keypoints(kps_xy, kps_conf) if kps_xy is not None else None,
    )


def _sample_person():
    kps = [[0.0, 0.0]] * 17
    kcf = [0.0] * 17
    kps[0], kcf[0] = [200.0, 100.0], 0.9   # nose
    kps[1], kcf[1] = [210.0, 90.0], 0.9    # l_eye
    kps[2], kcf[2] = [190.0, 90.0], 0.9    # r_eye
    kps[3], kcf[3] = [225.0, 100.0], 0.9   # l_ear
    kps[4], kcf[4] = [175.0, 100.0], 0.9   # r_ear
    kps[5], kcf[5] = [245.0, 160.0], 0.9   # l_shoulder
    kps[6], kcf[6] = [155.0, 160.0], 0.9   # r_shoulder
    kps[9], kcf[9] = [235.0, 260.0], 0.9   # l_wrist
    kps[10], kcf[10] = [165.0, 260.0], 0.9 # r_wrist
    res = _pose_result([[120.0, 50.0, 280.0, 380.0]], [0.92], [kps], [kcf])
    return extract_primary_person(res)


class ScenarioCTests(unittest.TestCase):
    def test_phone_class_id_accepts_single_and_coco_and_rejects_others(self):
        self.assertEqual(phone_class_id(SimpleNamespace(names={0: 'phone'})), 0)
        self.assertEqual(phone_class_id(SimpleNamespace(names={0: 'person', 67: 'cell phone'})), 67)
        with self.assertRaises(ValueError):
            phone_class_id(SimpleNamespace(names={0: 'texting', 1: 'calling'}))

    def test_extract_primary_person_picks_largest_valid_person(self):
        self.assertIsNone(extract_primary_person(_pose_result(None, [])))
        self.assertIsNone(extract_primary_person(_pose_result([[0, 0, 500, 500]], [0.20])))

        kps_small = [[10.0, 10.0]] * 17
        kcf_small = [0.9] * 17
        kps_big = [[0.0, 0.0]] * 17
        kcf_big = [0.0] * 17
        kps_big[3], kcf_big[3] = [330.0, 120.0], 0.9
        kps_big[4], kcf_big[4] = [270.0, 120.0], 0.9
        res = _pose_result(
            [[10, 10, 60, 110], [200, 60, 400, 420], [0, 0, 640, 480]],
            [0.95, 0.85, 0.10],
            [kps_small, kps_big, kps_small],
            [kcf_small, kcf_big, kcf_small],
        )
        person = extract_primary_person(res)
        self.assertIsNotNone(person)
        self.assertEqual(person['box'], [200, 60, 400, 420])
        self.assertGreaterEqual(person['head_scale'], 60.0)

        # Fallback when no head keypoints meet confidence threshold
        no_head = extract_primary_person(_pose_result([[100.0, 40.0, 260.0, 340.0]], [0.9], [[[0, 0]] * 17], [[0.0] * 17]))
        self.assertIsNotNone(no_head)
        self.assertEqual(no_head['head_pts'], {})
        self.assertGreater(no_head['head_max_y'], 40.0)

    def test_classify_calling_texting_passenger_and_require_wrist(self):
        person = _sample_person()
        phones = [
            {'confidence': 0.80, 'xyxy': [170.0, 85.0, 195.0, 130.0]},   # near ear -> calling
            {'confidence': 0.70, 'xyxy': [170.0, 245.0, 200.0, 285.0]},  # near wrist below head -> texting
            {'confidence': 0.85, 'xyxy': [500.0, 200.0, 535.0, 255.0]},  # passenger far outside driver ROI -> filtered
            {'confidence': 0.15, 'xyxy': [170.0, 245.0, 200.0, 285.0]},  # below conf_thr -> ignored
        ]
        out = classify_phones_with_pose(phones, person, conf_thr=0.25, require_wrist=False)
        self.assertEqual(out['raw_phone_count'], 3)
        self.assertEqual(out['driver_phone_count'], 2)
        self.assertEqual([d['class_name'] for d in out['detections']], ['calling', 'texting'])

        # Mounted phone inside expanded driver box but far from wrists & not near head
        mount_phone = [{'confidence': 0.75, 'xyxy': [285.0, 340.0, 305.0, 375.0]}]
        # Without require_wrist it falls inside driver box -> texting
        self.assertEqual(
            classify_phones_with_pose(mount_phone + [phones[0]], person, conf_thr=0.25, require_wrist=False)['driver_phone_count'],
            2,
        )
        # With require_wrist=True mount phone is dropped, calling phone overlapping head_box is kept
        strict = classify_phones_with_pose(mount_phone + [phones[0]], person, conf_thr=0.25, require_wrist=True)
        self.assertEqual([d['class_name'] for d in strict['detections']], ['calling'])

    def test_classify_no_person_fallback_and_overlay(self):
        phones = [{'confidence': 0.60, 'xyxy': [100.0, 100.0, 130.0, 150.0]}]
        fb = classify_phones_with_pose(phones, None, conf_thr=0.25, require_wrist=False)
        self.assertEqual(len(fb['detections']), 1)
        self.assertEqual(fb['detections'][0]['class_name'], 'texting')
        self.assertEqual(fb['detections'][0]['reason'], 'no_person_fallback_texting')

        strict_none = classify_phones_with_pose(phones, None, conf_thr=0.25, require_wrist=True)
        self.assertEqual(strict_none['detections'], [])

        self.assertIsNone(person_overlay(None))
        ov = person_overlay(_sample_person())
        self.assertEqual(len(ov['head_box']), 4)
        self.assertEqual(len(ov['head_pts']), 5)
        self.assertEqual(len(ov['wrist_pts']), 2)

    def test_oversized_close_to_camera_phone_is_texting_and_tight_head_box(self):
        kps = [[0.0, 0.0]] * 17
        kcf = [0.0] * 17
        kps[0], kcf[0] = [760.1, 457.3], 0.95
        kps[1], kcf[1] = [790.8, 421.8], 0.95
        kps[2], kcf[2] = [718.3, 418.7], 0.95
        kps[3], kcf[3] = [829.6, 442.2], 0.95
        kps[4], kcf[4] = [650.8, 439.1], 0.95
        kps[5], kcf[5] = [890.0, 620.0], 0.90
        kps[6], kcf[6] = [580.0, 620.0], 0.90
        kps[9], kcf[9] = [1075.1, 735.5], 0.90
        kps[10], kcf[10] = [810.0, 736.6], 0.90
        person = extract_primary_person(_pose_result([[500.0, 320.0, 1120.0, 810.0]], [0.95], [kps], [kcf]))
        self.assertIsNotNone(person)
        phone_box = [904.7, 396.2, 1082.6, 755.1]
        self.assertFalse(boxes_overlap(phone_box, person['head_box']))
        out = classify_phones_with_pose([{'confidence': 0.84, 'xyxy': phone_box}], person, conf_thr=0.40)
        self.assertEqual(len(out['detections']), 1)
        self.assertEqual(out['detections'][0]['class_name'], 'texting')
        self.assertEqual(out['detections'][0]['reason'], 'oversized_close_to_camera')

    def test_high_hand_texting_beside_face_is_not_calling(self):
        kps = [[0.0, 0.0]] * 17
        kcf = [0.0] * 17
        kps[0], kcf[0] = [320.0, 180.0], 0.9
        kps[1], kcf[1] = [332.0, 170.0], 0.9
        kps[2], kcf[2] = [308.0, 170.0], 0.9
        kps[3], kcf[3] = [355.0, 178.0], 0.9
        kps[4], kcf[4] = [285.0, 178.0], 0.9
        person = extract_primary_person(_pose_result([[240.0, 110.0, 450.0, 420.0]], [0.9], [kps], [kcf]))
        self.assertIsNotNone(person)
        # ph_h = 55 (~0.77 * s_h), edge ~0.64 * s_h from ear, center ~1.1 * s_h from ear
        out = classify_phones_with_pose([{'confidence': 0.80, 'xyxy': [400.0, 175.0, 435.0, 230.0]}], person, conf_thr=0.40)
        self.assertEqual(out['detections'][0]['class_name'], 'texting')

    def test_frontal_and_profile_calling_preserved(self):
        # Side-profile person with only nose + right ear visible (narrow x_span = 20)
        kps = [[0.0, 0.0]] * 17
        kcf = [0.0] * 17
        kps[0], kcf[0] = [300.0, 150.0], 0.9
        kps[4], kcf[4] = [280.0, 152.0], 0.9
        kps[5], kcf[5] = [320.0, 230.0], 0.9
        kps[6], kcf[6] = [290.0, 230.0], 0.9
        profile = extract_primary_person(_pose_result([[220.0, 90.0, 420.0, 400.0]], [0.9], [kps], [kcf]))
        self.assertIsNotNone(profile)
        hb = profile['head_box']
        self.assertGreaterEqual(hb[2] - hb[0], 1.10 * profile['head_scale'] - 1e-6)
        out = classify_phones_with_pose([{'confidence': 0.78, 'xyxy': [270.0, 130.0, 305.0, 185.0]}], profile, conf_thr=0.40)
        self.assertEqual(out['detections'][0]['class_name'], 'calling')

    def test_frontal_eye_nose_and_midline_veto(self):
        person = _sample_person()  # nose=(200,100), eyes=(210/190,90), ears=(225/175,100), s_h=50
        # 1. Phone blocking nose & eyes in frontal view -> texting
        front_block = classify_phones_with_pose(
            [{'confidence': 0.82, 'xyxy': [185.0, 85.0, 215.0, 135.0]}], person, conf_thr=0.40
        )
        self.assertEqual(front_block['detections'][0]['class_name'], 'texting')
        self.assertEqual(front_block['detections'][0]['reason'], 'blocking_front_face')

        # 2. Phone dead-center below nose between both ears -> texting
        centered = classify_phones_with_pose(
            [{'confidence': 0.80, 'xyxy': [188.0, 108.0, 212.0, 155.0]}], person, conf_thr=0.40
        )
        self.assertEqual(centered['detections'][0]['class_name'], 'texting')
        self.assertEqual(centered['detections'][0]['reason'], 'blocking_front_face')

        # 3. Phone pressed against left ear even if edge touches outer eye -> still calling
        ear_call = classify_phones_with_pose(
            [{'confidence': 0.85, 'xyxy': [208.0, 85.0, 240.0, 135.0]}], person, conf_thr=0.40
        )
        self.assertEqual(ear_call['detections'][0]['class_name'], 'calling')

        # 4. Side/profile view (narrow eye_span < 0.35*s_h, one ear only) overlapping nose -> still calling
        kps = [[0.0, 0.0]] * 17
        kcf = [0.0] * 17
        kps[0], kcf[0] = [300.0, 150.0], 0.9
        kps[1], kcf[1] = [295.0, 145.0], 0.9
        kps[2], kcf[2] = [288.0, 145.0], 0.9
        kps[4], kcf[4] = [280.0, 152.0], 0.9
        kps[5], kcf[5] = [320.0, 230.0], 0.9
        kps[6], kcf[6] = [290.0, 230.0], 0.9
        profile = extract_primary_person(_pose_result([[220.0, 90.0, 420.0, 400.0]], [0.9], [kps], [kcf]))
        profile_call = classify_phones_with_pose(
            [{'confidence': 0.80, 'xyxy': [270.0, 130.0, 305.0, 185.0]}], profile, conf_thr=0.40
        )
        self.assertEqual(profile_call['detections'][0]['class_name'], 'calling')


if __name__ == '__main__':
    unittest.main()
