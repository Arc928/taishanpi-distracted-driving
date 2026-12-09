"""Unit tests for Phase 4A face DMS (RetinaFace + 2d106det postprocessing, metrics, temporal state machine)."""
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np
import yaml

from core import config as current_config
from core import registry
from core.face_metrics import (
    CANONICAL_FACE_3D,
    EYE_LEFT_6,
    EYE_RIGHT_6,
    MOUTH_CORNERS,
    MOUTH_VERT_PAIRS,
    PNP_6_INDICES,
    DriverBaselineCalibrator,
    compute_ear,
    compute_mar,
    estimate_head_pose,
    extract_face_metrics,
)
from core.io import csv_rows
from core.sources import localize
from deploy_rknn.board.engine import ScenarioCBoardEngine, draw_overlay
from deploy_rknn.face_postprocess import (
    decode_landmark106_outputs,
    decode_retinaface_outputs,
    face_box_from_landmarks,
    generate_retinaface_priors,
    pick_primary_face,
    prepare_landmark_crop,
    prepare_retinaface_onnx,
    prepare_retinaface_rknn,
)
from deploy_rknn.rknn_postprocess import letterbox_bgr
from deploy_rknn.temporal import DmsTemporalTracker

YOLO_PHONE_DIR = Path(__file__).resolve().parents[1]


def _make_metrics(
    ear: float = 0.26,
    ear_left: float | None = None,
    ear_right: float | None = None,
    mar: float = 0.10,
    yaw_deg: float = 0.0,
    pitch_deg: float = 0.0,
    pose_ok: bool = True,
) -> dict:
    el = ear if ear_left is None else ear_left
    er = ear if ear_right is None else ear_right
    return {
        'face_box': [180.0, 100.0, 340.0, 290.0],
        'confidence': 0.99,
        'ear_left': float(el),
        'ear_right': float(er),
        'ear': 0.5 * (float(el) + float(er)),
        'mar': float(mar),
        'yaw_deg': float(yaw_deg),
        'pitch_deg': float(pitch_deg),
        'roll_deg': 0.0,
        'pose_ok': bool(pose_ok),
    }


def _warmup_tracker(tracker: DmsTemporalTracker, start_t: float = 0.0, yaw_0: float = 0.0) -> float:
    t = start_t
    for i in range(16):
        t = start_t + i * 0.25
        res = tracker.update([], _make_metrics(ear=0.26, mar=0.10, yaw_deg=yaw_0, pitch_deg=5.0), now=t)
    assert res['baseline']['calibrated'] is True
    return t


class FaceDmsTests(unittest.TestCase):
    def test_retinaface_priors_decode_and_softmax_guard(self):
        priors = generate_retinaface_priors((320, 320))
        self.assertEqual(priors.shape, (4200, 4))

        img = np.zeros((480, 640, 3), dtype=np.uint8)
        t_onnx, meta = prepare_retinaface_onnx(img)
        t_rknn, meta_r = prepare_retinaface_rknn(img)
        self.assertEqual(t_onnx.shape, (1, 3, 320, 320))
        self.assertEqual(t_onnx.dtype, np.float32)
        self.assertEqual(t_rknn.shape, (1, 320, 320, 3))
        self.assertEqual(t_rknn.dtype, np.uint8)
        self.assertEqual(meta['pad_y'], meta_r['pad_y'])

        # Pick anchor 100 and encode zero offsets -> exact prior box & center landmarks
        idx = 100
        cx, cy, pw, ph = priors[idx]
        loc = np.zeros((1, 4200, 4), dtype=np.float32)
        conf_prob = np.zeros((1, 4200, 2), dtype=np.float32)
        conf_prob[0, :, 0] = 0.99
        conf_prob[0, :, 1] = 0.01
        conf_prob[0, idx, 0] = 0.05
        conf_prob[0, idx, 1] = 0.95
        landm = np.zeros((1, 4200, 10), dtype=np.float32)

        # Also test shuffled output order + raw logits
        conf_logit = np.full((1, 4200, 2), -5.0, dtype=np.float32)
        conf_logit[0, :, 0] = 5.0
        conf_logit[0, idx, 0] = -2.0
        conf_logit[0, idx, 1] = 3.0

        dets_prob = decode_retinaface_outputs([loc, conf_prob, landm], meta, conf_thr=0.50)
        dets_logit = decode_retinaface_outputs([conf_logit, landm, loc], meta, conf_thr=0.50)
        self.assertEqual(len(dets_prob), 1)
        self.assertEqual(len(dets_logit), 1)

        expected_box = np.array([
            ((cx - 0.5 * pw) * 320.0 - meta['pad_x']) / meta['ratio'],
            ((cy - 0.5 * ph) * 320.0 - meta['pad_y']) / meta['ratio'],
            ((cx + 0.5 * pw) * 320.0 - meta['pad_x']) / meta['ratio'],
            ((cy + 0.5 * ph) * 320.0 - meta['pad_y']) / meta['ratio'],
        ])
        expected_box[[0, 2]] = np.clip(expected_box[[0, 2]], 0.0, 640.0)
        expected_box[[1, 3]] = np.clip(expected_box[[1, 3]], 0.0, 480.0)
        np.testing.assert_allclose(dets_prob[0]['xyxy'], expected_box, atol=1e-4)
        np.testing.assert_allclose(dets_logit[0]['xyxy'], expected_box, atol=1e-4)

        # Primary face selection ignores tiny faces and favors prefer_box
        picked = pick_primary_face([
            {'xyxy': [10.0, 10.0, 25.0, 25.0], 'confidence': 0.99},
            {'xyxy': [100.0, 100.0, 200.0, 220.0], 'confidence': 0.85},
            {'xyxy': [400.0, 100.0, 505.0, 225.0], 'confidence': 0.80},
        ], prefer_box=[95.0, 95.0, 205.0, 225.0])
        self.assertIsNotNone(picked)
        self.assertEqual(picked['xyxy'], [100.0, 100.0, 200.0, 220.0])

    def test_landmark_affine_roundtrip_and_box_from_landmarks(self):
        bgr = np.zeros((480, 640, 3), dtype=np.uint8)
        face_box = [220.0, 110.0, 360.0, 280.0]
        crop, M, IM = prepare_landmark_crop(bgr, face_box)
        self.assertEqual(crop.shape, (192, 192, 3))

        # Build known original-image 106 points, project into 192x192 via M, normalize to [-1, 1]
        rng = np.random.default_rng(7)
        orig_pts = np.column_stack([
            rng.uniform(230.0, 350.0, size=106),
            rng.uniform(120.0, 270.0, size=106),
        ]).astype(np.float32)
        crop_pts = (M @ np.hstack([orig_pts, np.ones((106, 1), dtype=np.float32)]).T).T
        norm_out = (crop_pts / 96.0 - 1.0).reshape(1, 212)
        recovered = decode_landmark106_outputs([norm_out], IM)
        np.testing.assert_allclose(recovered, orig_pts, atol=1e-3)

        est_box = face_box_from_landmarks(orig_pts, img_w=640, img_h=480)
        self.assertTrue(0.0 <= est_box[0] < est_box[2] <= 640.0)
        self.assertTrue(0.0 <= est_box[1] < est_box[3] <= 480.0)

    def test_ear_mar_and_head_pose_signs(self):
        eye_open = np.array([[0, 0], [3, -3], [7, -3], [10, 0], [7, 3], [3, 3]], dtype=np.float32)
        eye_closed = np.array([[0, 0], [3, -0.4], [7, -0.4], [10, 0], [7, 0.4], [3, 0.4]], dtype=np.float32)
        self.assertAlmostEqual(compute_ear(eye_open), 0.60, places=3)
        self.assertLess(compute_ear(eye_closed), 0.10)

        lmk = np.zeros((106, 2), dtype=np.float32)
        lmk[MOUTH_CORNERS[0]] = [100.0, 200.0]
        lmk[MOUTH_CORNERS[1]] = [140.0, 200.0]
        for (t_idx, b_idx), x in zip(MOUTH_VERT_PAIRS, (112.0, 120.0, 128.0)):
            lmk[t_idx] = [x, 198.0]
            lmk[b_idx] = [x, 201.0]
        self.assertAlmostEqual(compute_mar(lmk), 0.075, places=3)
        for (t_idx, b_idx), x in zip(MOUTH_VERT_PAIRS, (112.0, 120.0, 128.0)):
            lmk[t_idx] = [x, 190.0]
            lmk[b_idx] = [x, 210.0]
        self.assertAlmostEqual(compute_mar(lmk), 0.50, places=3)

        cam = np.array([[640.0, 0.0, 320.0], [0.0, 640.0, 240.0], [0.0, 0.0, 1.0]])
        for rx, ry, check in (
            (0.0, 0.0, lambda p: abs(p['yaw_deg']) < 0.5 and abs(p['pitch_deg']) < 0.5 and p['pose_ok']),
            (25.0, 0.0, lambda p: p['pitch_deg'] < -20.0 and p['pose_ok']),   # nod down -> pitch < 0
            (-25.0, 0.0, lambda p: p['pitch_deg'] > 20.0 and p['pose_ok']),   # look up -> pitch > 0
            (0.0, 30.0, lambda p: p['yaw_deg'] < -25.0 and p['pose_ok']),     # face image-left -> yaw < 0
            (0.0, -30.0, lambda p: p['yaw_deg'] > 25.0 and p['pose_ok']),     # face image-right -> yaw > 0
        ):
            proj, _ = cv2.projectPoints(
                CANONICAL_FACE_3D,
                np.radians([rx, ry, 0.0]),
                np.array([0.0, 0.0, 2500.0]),
                cam,
                None,
            )
            fake_lmk = np.zeros((106, 2), dtype=np.float32)
            for k, idx in enumerate(PNP_6_INDICES):
                fake_lmk[idx] = proj.reshape(-1, 2)[k]
            pose = estimate_head_pose(fake_lmk, 640, 480)
            self.assertTrue(check(pose), f'Failed pose check for {(rx, ry)}: {pose}')

    def test_baseline_calibrator_outlier_rejection_and_angled_camera(self):
        cal = DriverBaselineCalibrator(warmup_s=2.0, min_samples=5)
        # Outliers (closed eye, wide yawn, extreme yaw) should not enter samples
        for i in range(6):
            st = cal.update(_make_metrics(ear=0.05, mar=0.10, yaw_deg=-45.0), now=i * 0.5)
            self.assertFalse(st['calibrated'])
            self.assertEqual(st['samples'], 0)
        st = cal.update(_make_metrics(ear=0.25, mar=0.50, yaw_deg=-45.0), now=3.0)
        self.assertEqual(st['samples'], 0)

        # Clean angled dashboard samples (-48 deg) should calibrate
        for i in range(5):
            st = cal.update(_make_metrics(ear=0.22, mar=0.08, yaw_deg=-48.0, pitch_deg=6.0), now=3.5 + i * 0.25)
        self.assertTrue(st['calibrated'])
        self.assertAlmostEqual(st['ear_0'], 0.22, places=3)
        self.assertAlmostEqual(st['yaw_0'], -48.0, places=1)
        cal.reset()
        self.assertFalse(cal.update(None, now=10.0)['calibrated'])

    def test_dms_temporal_tracker_fatigue_distraction_and_priority(self):
        # 1) Eye microsleep + PERCLOS + perspective guard
        tr = DmsTemporalTracker(warmup_s=3.0, min_calib_samples=12, perclos_min_valid_s=6.0)
        t = _warmup_tracker(tr, start_t=0.0, yaw_0=-40.0)

        # Brief blink (0.25s) does not alert
        t += 0.25
        self.assertFalse(tr.update([], _make_metrics(ear=0.10, yaw_deg=-40.0), now=t)['active'])
        t += 0.25
        self.assertFalse(tr.update([], _make_metrics(ear=0.26, yaw_deg=-40.0), now=t)['active'])

        # Perspective guard during 30 deg turn (far eye 0.05, near eye 0.27) does not false-trigger closed eyes
        for _ in range(8):
            t += 0.25
            res = tr.update([], _make_metrics(ear_left=0.05, ear_right=0.27, yaw_deg=-10.0), now=t)
            self.assertNotIn('fatigue_eyes', res['active_alerts'])
        # Return forward and clear turn
        for _ in range(4):
            t += 0.25
            tr.update([], _make_metrics(ear=0.26, yaw_deg=-40.0), now=t)

        # Continuous closed eyes >= 1.5s -> fatigue_eyes
        for _ in range(7):
            t += 0.25
            res = tr.update([], _make_metrics(ear=0.09, yaw_deg=-40.0), now=t)
        self.assertTrue(res['active'])
        self.assertEqual(res['label'], 'fatigue_eyes')
        self.assertIn('fatigue_eyes', res['active_alerts'])

        # Priority: fatigue_eyes stays above calling even when phone detected
        phone_det = [{'class_id': 1, 'class_name': 'calling', 'confidence': 0.9, 'xyxy': [0, 0, 10, 10]}]
        for _ in range(5):
            t += 0.20
            res = tr.update(phone_det, _make_metrics(ear=0.09, yaw_deg=-40.0), now=t)
        self.assertIn('calling', res['active_alerts'])
        self.assertEqual(res['label'], 'fatigue_eyes')

        # 2) PERCLOS over rolling window
        tr2 = DmsTemporalTracker(warmup_s=3.0, min_calib_samples=12, perclos_min_valid_s=6.0, perclos_thr=0.28)
        t = _warmup_tracker(tr2, start_t=0.0)
        # 2.5s neutral + 3x (1.0s closed, 1.0s open) => >=3.0s closed / ~9.5s total (~31.6% >= 28%)
        for _ in range(10):
            t += 0.25
            tr2.update([], _make_metrics(ear=0.26), now=t)
        for cycle in range(3):
            for _ in range(4):  # 1.0s closed
                t += 0.25
                res = tr2.update([], _make_metrics(ear=0.10), now=t)
            for _ in range(4):  # 1.0s open
                t += 0.25
                res = tr2.update([], _make_metrics(ear=0.26), now=t)
        self.assertIn('fatigue_perclos', res['active_alerts'])
        self.assertNotIn('fatigue_eyes', res['active_alerts'])

        # 3) Yawning: 1 short yawn ignored, 2nd short yawn triggers; long yawn triggers & latches
        tr3 = DmsTemporalTracker(warmup_s=3.0, min_calib_samples=12)
        t = _warmup_tracker(tr3, start_t=0.0)
        # Normal speech burst (0.5s) -> ignored
        for _ in range(2):
            t += 0.25
            res = tr3.update([], _make_metrics(mar=0.45), now=t)
        self.assertEqual(res['fatigue']['yawn_count_60s'], 0)
        # 1st yawn (1.25s) -> counted as 1, no alert yet
        for _ in range(5):
            t += 0.25
            res = tr3.update([], _make_metrics(mar=0.45), now=t)
        self.assertEqual(res['fatigue']['yawn_count_60s'], 1)
        self.assertNotIn('fatigue_yawn', res['active_alerts'])
        # Close mouth 3s
        for _ in range(12):
            t += 0.25
            tr3.update([], _make_metrics(mar=0.10), now=t)
        # 2nd yawn (1.25s) -> count 2 -> triggers fatigue_yawn
        for _ in range(5):
            t += 0.25
            res = tr3.update([], _make_metrics(mar=0.46), now=t)
        self.assertIn('fatigue_yawn', res['active_alerts'])

        # 4) Nodding off suppressed by active texting, fires when no phone
        tr4 = DmsTemporalTracker(warmup_s=3.0, min_calib_samples=12)
        t = _warmup_tracker(tr4, start_t=0.0)
        text_det = [{'class_id': 0, 'class_name': 'texting', 'confidence': 0.85, 'xyxy': [0, 0, 10, 10]}]
        for _ in range(10):
            t += 0.25
            res = tr4.update(text_det, _make_metrics(pitch_deg=-22.0), now=t)
        self.assertNotIn('fatigue_nod', res['active_alerts'])
        self.assertIn('texting', res['active_alerts'])
        # Clear phone window first, then nod without phone for >= 2.0s -> fires fatigue_nod
        for _ in range(8):
            t += 0.25
            tr4.update([], _make_metrics(pitch_deg=5.0), now=t)
        for _ in range(10):
            t += 0.25
            res = tr4.update([], _make_metrics(pitch_deg=-22.0), now=t)
        self.assertIn('fatigue_nod', res['active_alerts'])

        # 5) Mirror glance (<2.5s) ignored; sustained turn -> looking_away vs talking_passenger
        tr5 = DmsTemporalTracker(warmup_s=3.0, min_calib_samples=12)
        t = _warmup_tracker(tr5, start_t=0.0, yaw_0=0.0)
        for _ in range(4):  # 1.0s mirror glance
            t += 0.25
            res = tr5.update([], _make_metrics(yaw_deg=32.0, mar=0.10), now=t)
        self.assertFalse(res['active'])
        for _ in range(4):  # recover forward
            t += 0.25
            tr5.update([], _make_metrics(yaw_deg=2.0, mar=0.10), now=t)

        # Quiet turn for 2.75s -> looking_away
        for _ in range(11):
            t += 0.25
            res = tr5.update([], _make_metrics(yaw_deg=35.0, mar=0.10), now=t)
        self.assertEqual(res['label'], 'looking_away')

        # Recover forward >= 0.6s -> clear
        for _ in range(4):
            t += 0.25
            res = tr5.update([], _make_metrics(yaw_deg=0.0, mar=0.10), now=t)
        self.assertFalse(res['active'])

        # Turn + mouth activity -> talking_passenger
        mars = [0.10, 0.24, 0.11, 0.25, 0.10, 0.23, 0.11, 0.26, 0.10, 0.22, 0.12]
        for mv in mars:
            t += 0.25
            res = tr5.update([], _make_metrics(yaw_deg=35.0, mar=mv), now=t)
        self.assertEqual(res['label'], 'talking_passenger')

    def test_engine_face_interval_caching_and_real_onnx_smoke(self):
        class _FakeInput:
            def __init__(self, name='input'):
                self.name = name

        class _CountingOnnxRunner:
            def __init__(self, outs):
                self.outs = outs
                self.calls = 0

            def get_inputs(self):
                return [_FakeInput()]

            def run(self, _names, _feed):
                self.calls += 1
                return self.outs

        empty_phone = [
            np.zeros((1, c, hw, hw), dtype=np.float32)
            for hw in (80, 40, 20)
            for c in (64, 1)
        ]
        empty_pose = [
            np.zeros((1, c, hw, hw), dtype=np.float32)
            for hw in (80, 40, 20)
            for c in (64, 1, 51)
        ]

        # Valid neutral 106 landmarks with realistic PnP geometry inside the detected face box
        priors = generate_retinaface_priors((320, 320))
        rf_loc = np.zeros((1, 4200, 4), dtype=np.float32)
        rf_conf = np.zeros((1, 4200, 2), dtype=np.float32)
        rf_conf[0, :, 0] = 0.99
        rf_conf[0, :, 1] = 0.01
        rf_conf[0, 3900, 0] = 0.01
        rf_conf[0, 3900, 1] = 0.99
        rf_landm = np.zeros((1, 4200, 10), dtype=np.float32)

        _, rf_meta0 = prepare_retinaface_onnx(np.zeros((480, 640, 3), dtype=np.uint8))
        rf_box = decode_retinaface_outputs([rf_loc, rf_conf, rf_landm], rf_meta0, conf_thr=0.50)[0]['xyxy']
        _, M_crop, _ = prepare_landmark_crop(np.zeros((480, 640, 3), dtype=np.uint8), rf_box)
        fcx = 0.5 * (rf_box[0] + rf_box[2])
        fcy = 0.5 * (rf_box[1] + rf_box[3])
        fw = rf_box[2] - rf_box[0]
        fh = rf_box[3] - rf_box[1]
        cam = np.array([[640.0, 0.0, 320.0], [0.0, 640.0, 240.0], [0.0, 0.0, 1.0]])
        proj, _ = cv2.projectPoints(
            CANONICAL_FACE_3D,
            np.zeros((3, 1), dtype=np.float64),
            np.array([0.0, 0.0, 2500.0]),
            cam,
            None,
        )
        p6 = proj.reshape(-1, 2)
        p6_scaled = p6 - p6[0]
        scale_fit = 0.35 * min(fw, fh) / max(1.0, float(np.abs(p6_scaled).max()))
        orig_lmk = np.tile(np.array([[fcx, fcy]], dtype=np.float32), (106, 1))
        for k, idx in enumerate(PNP_6_INDICES):
            orig_lmk[idx] = np.array([fcx, fcy], dtype=np.float32) + p6_scaled[k].astype(np.float32) * scale_fit
        crop_lmk = (M_crop @ np.hstack([orig_lmk, np.ones((106, 1), dtype=np.float32)]).T).T
        lmk_norm = (crop_lmk / 96.0 - 1.0).astype(np.float32).reshape(1, 212)

        face_det_runner = _CountingOnnxRunner([rf_loc, rf_conf, rf_landm])
        face_lmk_runner = _CountingOnnxRunner([lmk_norm])

        engine = ScenarioCBoardEngine(
            'dummy_phone.onnx',
            'dummy_pose.onnx',
            backend='onnx',
            _runners=(_CountingOnnxRunner(empty_phone), _CountingOnnxRunner(empty_pose)),
            face_det_model_path='dummy_rf.onnx',
            face_lmk_model_path='dummy_lmk.onnx',
            face_interval=2,
            dms_warmup_s=0.0,
            dms_min_calib_samples=1,
            _face_runners=(face_det_runner, face_lmk_runner),
        )
        try:
            frame = np.zeros((480, 640, 3), dtype=np.uint8)
            r1 = engine.infer_frame(frame, now=1.0)
            self.assertTrue(r1['face_dms_enabled'])
            self.assertIn('face_det_ms', r1['timing_ms'])
            self.assertIn('face_lmk_ms', r1['timing_ms'])
            self.assertFalse(r1['face_used_cache'])
            self.assertEqual(face_det_runner.calls, 1)
            self.assertEqual(face_lmk_runner.calls, 1)

            r2 = engine.infer_frame(frame, now=1.1)
            self.assertTrue(r2['face_used_cache'])
            self.assertEqual(face_det_runner.calls, 1)
            self.assertEqual(face_lmk_runner.calls, 2)

            r3 = engine.infer_frame(frame, now=1.2)
            self.assertFalse(r3['face_used_cache'])
            self.assertEqual(face_det_runner.calls, 2)
            self.assertEqual(face_lmk_runner.calls, 3)

            engine.recalibrate_face()
            self.assertIsNone(engine._cached_face_box)
        finally:
            engine.close()

        # Real ONNX face smoke on 2 frontal 3MDAD val images
        det_onnx = current_config.face_dms_det_onnx(verify=True)
        lmk_onnx = current_config.face_dms_lmk_onnx(verify=True)
        val_front = [
            r for r in csv_rows(registry.path('mdad_selection_v1') / 'manifest.csv')
            if r['split'] == 'val' and r['view'] == 'front' and r['source_action'] == 'AC7'
        ][:2]
        real_engine = ScenarioCBoardEngine(
            'dummy_phone.onnx',
            'dummy_pose.onnx',
            backend='onnx',
            _runners=(_CountingOnnxRunner(empty_phone), _CountingOnnxRunner(empty_pose)),
            face_det_model_path=det_onnx,
            face_lmk_model_path=lmk_onnx,
            face_interval=2,
        )
        try:
            for row in val_front:
                bgr = cv2.imread(str(localize(row['source_image'])))
                res = real_engine.infer_frame(bgr, use_pose_cache=False, update_temporal=False)
                self.assertTrue(res['face_detected'], f"Expected face on {row['id']}")
                fm = res['face_metrics']
                self.assertTrue(0.05 < fm['ear'] < 0.50)
                self.assertTrue(0.0 <= fm['mar'] < 1.0)
                self.assertTrue(fm['pose_ok'])
                drawn = draw_overlay(bgr, res, show_face=True)
                self.assertEqual(drawn.shape, bgr.shape)
        finally:
            real_engine.close()

    def test_config_face_dms_and_bundle_packaging(self):
        self.assertTrue(current_config.face_dms_enabled())
        self.assertTrue(current_config.face_dms_det_onnx(verify=True).is_file())
        self.assertTrue(current_config.face_dms_lmk_onnx(verify=True).is_file())
        self.assertTrue(0.1 <= current_config.face_dms_conf() <= 0.95)
        self.assertGreaterEqual(current_config.face_dms_interval(), 1)

        # Optional face_dms: absent block returns None cleanly
        base = dict(current_config.load())
        no_fd = {k: v for k, v in base.items() if k != 'face_dms'}
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / 'no_fd.yaml'
            p.write_text(yaml.safe_dump(no_fd, allow_unicode=True), encoding='utf-8')
            self.assertIsNone(current_config.face_dms(p))
            self.assertFalse(current_config.face_dms_enabled(p))

            # prepare_board_bundle packages face_metrics.py and face_postprocess.py
            out_dir = Path(tmp) / 'board_bundle'
            res = subprocess.run(
                [sys.executable, str(YOLO_PHONE_DIR / 'deploy_rknn' / 'prepare_board_bundle.py'), '--output', str(out_dir)],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(res.returncode, 0, res.stderr + '\n' + res.stdout)
            self.assertTrue((out_dir / 'face_metrics.py').is_file())
            self.assertTrue((out_dir / 'face_postprocess.py').is_file())
            imp = subprocess.run(
                [sys.executable, '-c', 'import engine, face_metrics, face_postprocess, temporal'],
                cwd=str(out_dir),
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(imp.returncode, 0, imp.stderr + '\n' + imp.stdout)


if __name__ == '__main__':
    unittest.main()
