"""Unit tests for RKNN split-head decoding, letterbox scaling, temporal debouncer, hybrid cfg, and board engine."""
import math
import os
import subprocess
import sys
import tempfile
import threading
import time
import unittest
import zipfile
from pathlib import Path

import numpy as np

from core.scenario_c import extract_primary_person, extract_primary_person_from_arrays
from deploy_rknn import convert_pose_hybrid
from deploy_rknn.board.engine import ScenarioCBoardEngine
from deploy_rknn.board.run_board import AsyncMjpegEncoder, BoardStreamState, LatestFrameGrabber
from deploy_rknn.rknn_postprocess import (
    LetterboxPreprocessor,
    decode_phone_outputs,
    decode_pose_outputs,
    letterbox_bgr,
    prepare_onnx_input,
    prepare_rknn_input,
    scale_boxes,
    scale_keypoints,
)
from deploy_rknn.temporal import TemporalAlertTracker


def _empty_phone_outputs() -> list[np.ndarray]:
    outs = []
    for hw in (80, 40, 20):
        outs.append(np.zeros((1, 64, hw, hw), dtype=np.float32))
        outs.append(np.zeros((1, 1, hw, hw), dtype=np.float32))
    return outs


def _empty_pose_outputs() -> list[np.ndarray]:
    outs = []
    for hw in (80, 40, 20):
        outs.append(np.zeros((1, 64, hw, hw), dtype=np.float32))
        outs.append(np.zeros((1, 1, hw, hw), dtype=np.float32))
        outs.append(np.zeros((1, 51, hw, hw), dtype=np.float32))
    return outs


def _encode_dfl_cell(box_map: np.ndarray, y: int, x: int, ltrb: tuple[int, int, int, int]) -> None:
    box_map[0, :, y, x] = -20.0
    for c, bin_idx in enumerate(ltrb):
        box_map[0, c * 16 + bin_idx, y, x] = 20.0


class DeployRknnTests(unittest.TestCase):
    def test_letterbox_roundtrip_landscape_portrait_square(self):
        for h, w in ((720, 1280), (640, 480), (640, 640)):
            with self.subTest(shape=(h, w)):
                img = np.zeros((h, w, 3), dtype=np.uint8)
                lb, meta = letterbox_bgr(img, imgsz=640)
                self.assertEqual(lb.shape, (640, 640, 3))

                boxes = np.array([[10.0, 20.0, float(w - 15), float(h - 25)]], dtype=np.float32)
                lb_boxes = boxes.copy()
                lb_boxes[:, [0, 2]] = lb_boxes[:, [0, 2]] * meta['ratio'] + meta['pad_x']
                lb_boxes[:, [1, 3]] = lb_boxes[:, [1, 3]] * meta['ratio'] + meta['pad_y']
                restored_b = scale_boxes(lb_boxes, meta)
                np.testing.assert_allclose(restored_b, boxes, atol=1e-4)

                kpts = np.array([[[100.0, 150.0], [float(w - 30), float(h - 40)]]], dtype=np.float32)
                lb_kpts = kpts.copy()
                lb_kpts[:, :, 0] = lb_kpts[:, :, 0] * meta['ratio'] + meta['pad_x']
                lb_kpts[:, :, 1] = lb_kpts[:, :, 1] * meta['ratio'] + meta['pad_y']
                restored_k = scale_keypoints(lb_kpts, meta)
                np.testing.assert_allclose(restored_k, kpts, atol=1e-4)

    def test_decode_phone_outputs_dfl_nms_and_shape_guards(self):
        img = np.zeros((640, 640, 3), dtype=np.uint8)
        _, meta = letterbox_bgr(img, imgsz=640)
        outs = _empty_phone_outputs()

        # Stride 8 (scale 0): grid (x=20, y=30), ltrb=(2, 3, 4, 5) -> (18.5*8, 27.5*8, 24.5*8, 35.5*8)
        _encode_dfl_cell(outs[0], y=30, x=20, ltrb=(2, 3, 4, 5))
        outs[1][0, 0, 30, 20] = 0.88
        # Overlapping duplicate at adjacent cell with lower score should be suppressed by NMS
        _encode_dfl_cell(outs[0], y=30, x=21, ltrb=(3, 3, 3, 5))
        outs[1][0, 0, 30, 21] = 0.65
        # Distinct detection at stride 16 (scale 1): grid (x=5, y=6), ltrb=(1, 1, 2, 2)
        _encode_dfl_cell(outs[2], y=6, x=5, ltrb=(1, 1, 2, 2))
        outs[3][0, 0, 6, 5] = 0.52

        dets = decode_phone_outputs(outs, meta, conf_thr=0.40, nms_iou=0.50)
        self.assertEqual(len(dets), 2)
        self.assertAlmostEqual(dets[0]['confidence'], 0.88, places=4)
        np.testing.assert_allclose(dets[0]['xyxy'], [148.0, 220.0, 196.0, 284.0], atol=1e-3)
        self.assertAlmostEqual(dets[1]['confidence'], 0.52, places=4)
        np.testing.assert_allclose(dets[1]['xyxy'], [72.0, 88.0, 120.0, 136.0], atol=1e-3)

        with self.assertRaises(ValueError):
            decode_phone_outputs(outs[:5], meta)
        bad_shape = _empty_phone_outputs()
        bad_shape[1] = np.zeros((1, 2, 80, 80), dtype=np.float32)
        with self.assertRaises(ValueError):
            decode_phone_outputs(bad_shape, meta)

    def test_decode_pose_outputs_matches_extract_primary_person(self):
        img = np.zeros((640, 640, 3), dtype=np.uint8)
        _, meta = letterbox_bgr(img, imgsz=640)
        outs = _empty_pose_outputs()

        # Stride 16 (scale 1): grid (x=15, y=15) -> cell anchor (248, 248)
        stride = 16.0
        gx, gy = 15, 15
        _encode_dfl_cell(outs[3], y=gy, x=gx, ltrb=(5, 8, 5, 10))
        outs[4][0, 0, gy, gx] = 0.91

        target_kpts = {
            0: (250.0, 160.0, 0.95),
            1: (260.0, 150.0, 0.92),
            2: (240.0, 150.0, 0.92),
            3: (275.0, 158.0, 0.90),
            4: (225.0, 158.0, 0.90),
            5: (295.0, 220.0, 0.90),
            6: (205.0, 220.0, 0.90),
            9: (285.0, 300.0, 0.88),
            10: (215.0, 300.0, 0.88),
        }
        for k in range(17):
            if k in target_kpts:
                tx, ty, tv = target_kpts[k]
                raw_x = ((tx / stride) - gx) / 2.0
                raw_y = ((ty / stride) - gy) / 2.0
                raw_v = math.log(tv / (1.0 - tv))
            else:
                raw_x = raw_y = 0.0
                raw_v = -20.0
            outs[5][0, k * 3 + 0, gy, gx] = raw_x
            outs[5][0, k * 3 + 1, gy, gx] = raw_y
            outs[5][0, k * 3 + 2, gy, gx] = raw_v

        boxes, confs, kxy, kcf = decode_pose_outputs(outs, meta, conf_thr=0.25, nms_iou=0.50)
        self.assertEqual(len(boxes), 1)
        np.testing.assert_allclose(boxes[0], [168.0, 120.0, 328.0, 408.0], atol=1e-3)
        person = extract_primary_person_from_arrays(boxes, confs, kxy, kcf, min_person_conf=0.25)
        self.assertIsNotNone(person)
        self.assertAlmostEqual(person['head_pts'][0][0], 250.0, places=3)
        self.assertAlmostEqual(person['head_pts'][0][1], 160.0, places=3)
        self.assertAlmostEqual(person['wrist_pts'][9][0], 285.0, places=3)
        self.assertAlmostEqual(person['wrist_pts'][10][1], 300.0, places=3)

        # Confirm wrapper compatibility with extract_primary_person
        class _Arr:
            def __init__(self, v):
                self.v = v

            def cpu(self):
                return self

            def tolist(self):
                return self.v

        from types import SimpleNamespace
        fake_res = SimpleNamespace(
            boxes=SimpleNamespace(xyxy=_Arr(boxes), conf=_Arr(confs), __len__=lambda s: len(boxes)),
            keypoints=SimpleNamespace(xy=_Arr(kxy), conf=_Arr(kcf)),
        )
        # Ensure identical head_box & head_scale
        fake_res.boxes = type('B', (), {'xyxy': _Arr(boxes), 'conf': _Arr(confs), '__len__': lambda self: len(boxes)})()
        person_wrapped = extract_primary_person(fake_res)
        self.assertEqual(person['head_box'], person_wrapped['head_box'])
        self.assertEqual(person['head_scale'], person_wrapped['head_scale'])

        with self.assertRaises(ValueError):
            decode_pose_outputs(outs[:8], meta)

    def test_temporal_alert_tracker_hysteresis_and_reset(self):
        # Cold-start: min_hits=3 prevents triggering with 2 hits even if 2/4 == 0.50
        t_cold = TemporalAlertTracker(window_size=4, trigger_ratio=0.5, release_ratio=0.25, min_hits=3)
        self.assertFalse(t_cold.update([{'class_name': 'texting'}])['active'])
        self.assertFalse(t_cold.update([{'class_name': 'texting'}])['active'])
        s3 = t_cold.update([{'class_name': 'texting'}])
        self.assertTrue(s3['active'])
        self.assertEqual(s3['label'], 'texting')

        # Hysteresis hold & release
        tracker = TemporalAlertTracker(window_size=8, trigger_ratio=0.5, release_ratio=0.25, min_hits=3)
        for _ in range(3):
            self.assertFalse(tracker.update([{'class_name': 'calling'}])['active'])
        # 4th hit reaches 4/8 = 0.50 -> active calling
        st = tracker.update([{'class_name': 'calling'}])
        self.assertTrue(st['active'])
        self.assertEqual(st['label'], 'calling')

        # 6 empty frames push hits down to 2/8 = 0.25 (still held), then 7th empty hits 1/8 = 0.125 (released)
        for _ in range(6):
            st = tracker.update([])
        self.assertTrue(st['active'])
        self.assertEqual(st['hit_count'], 2)
        st = tracker.update([])
        self.assertFalse(st['active'])
        self.assertIsNone(st['label'])

        tracker.reset()
        self.assertEqual(tracker.update([])['window_len'], 1)

    def test_board_engine_on_demand_pose_gating(self):
        class _FakeRknnRunner:
            def __init__(self, outs):
                self.outs = outs
                self.calls = 0

            def inference(self, inputs, data_format=None):
                self.calls += 1
                self.last_input = inputs[0]
                self.last_data_format = data_format
                return self.outs

            def release(self):
                return None

        empty_ph = _empty_phone_outputs()
        pose_outs = _empty_pose_outputs()
        _encode_dfl_cell(pose_outs[3], y=15, x=15, ltrb=(5, 8, 5, 10))
        pose_outs[4][0, 0, 15, 15] = 0.90
        # Nose near (248, 160)
        pose_outs[5][0, 0, 15, 15] = ((248.0 / 16.0) - 15) / 2.0
        pose_outs[5][0, 1, 15, 15] = ((160.0 / 16.0) - 15) / 2.0
        pose_outs[5][0, 2, 15, 15] = 3.0

        ph_runner = _FakeRknnRunner(empty_ph)
        ps_runner = _FakeRknnRunner(pose_outs)
        engine = ScenarioCBoardEngine(
            'dummy_phone.rknn',
            'dummy_pose.rknn',
            backend='rknn',
            conf_thr=0.40,
            _runners=(ph_runner, ps_runner),
        )

        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        r0 = engine.infer_frame(frame)
        self.assertFalse(r0['pose_triggered'])
        self.assertEqual(r0['detections'], [])
        self.assertEqual(ph_runner.calls, 1)
        self.assertEqual(ps_runner.calls, 0)
        self.assertEqual(ph_runner.last_input.shape, (1, 640, 640, 3))
        self.assertEqual(ph_runner.last_input.dtype, np.uint8)
        self.assertEqual(ph_runner.last_data_format, ['nhwc'])

        # Now place a phone near the nose -> triggers pose once and classifies calling
        ph_with_phone = _empty_phone_outputs()
        _encode_dfl_cell(ph_with_phone[0], y=25, x=30, ltrb=(2, 2, 2, 2))
        ph_with_phone[1][0, 0, 25, 30] = 0.85
        ph_runner.outs = ph_with_phone

        r1 = engine.infer_frame(frame)
        self.assertTrue(r1['pose_triggered'])
        self.assertEqual(ps_runner.calls, 1)
        self.assertEqual(len(r1['detections']), 1)
        self.assertEqual(r1['detections'][0]['class_name'], 'calling')
        engine.close()

    def test_hybrid_pose_layer_selection_and_cfg_patching(self):
        quant_params = {
            '@/model.0/conv/Conv:out0': {'dtype': 'int8'},
            '@/model.23/cv2.0/cv2.0.2/Conv:out0': {'dtype': 'int8'},
            '@/model.23/cv4.0/cv4.0.0/conv/Conv:out0': {'dtype': 'int8'},
            '@/model.23/cv4.0/cv4.0.1/conv/Conv:out0': {'dtype': 'int8'},
            '@/model.23/cv4.0/cv4.0.2/Conv:out0': {'dtype': 'int8'},
            '@/model.23/cv4.0/cv4.0.2/Conv:weight': {'dtype': 'int8'},
            '@/model.23/cv4.1/cv4.1.1/conv/Conv:out0': {'dtype': 'int8'},
            '@/model.23/cv4.1/cv4.1.2/Conv:out0': {'dtype': 'int8'},
            '@/model.23/cv4.2/cv4.2.2/Conv:out0': {'dtype': 'int8'},
            'kpt_0': {'dtype': 'int8'},
            'kpt_1': {'dtype': 'int8'},
            'kpt_2': {'dtype': 'int8'},
        }

        kpt_out = convert_pose_hybrid.select_hybrid_layers(quant_params, 'kpt_out')
        self.assertEqual(
            kpt_out,
            [
                '@/model.23/cv4.0/cv4.0.2/Conv:out0',
                '@/model.23/cv4.1/cv4.1.2/Conv:out0',
                '@/model.23/cv4.2/cv4.2.2/Conv:out0',
                'kpt_0',
                'kpt_1',
                'kpt_2',
            ],
        )

        cv4_head = convert_pose_hybrid.select_hybrid_layers(quant_params, 'cv4_head')
        self.assertEqual(len(cv4_head), 9)
        self.assertNotIn('@/model.23/cv4.0/cv4.0.2/Conv:weight', cv4_head)
        self.assertNotIn('@/model.23/cv2.0/cv2.0.2/Conv:out0', cv4_head)

        raw_cfg = (
            '%YAML 1.2\n'
            '---\n'
            'hybrid_quantization_action: modify\n'
            'custom_quantize_layers:\n'
            '  "@/model.0/conv/Conv:out0": float16\n'
            'quantize_parameters:\n'
            '  "@/model.0/conv/Conv:out0":\n'
            '    dtype: int8\n'
            '  "@/model.23/cv4.0/cv4.0.2/Conv:out0":\n'
            '    dtype: int8\n'
            '  kpt_0:\n'
            '    dtype: int8\n'
        )
        with tempfile.TemporaryDirectory() as td:
            src = Path(td) / 'pose.quantization.cfg'
            dst_fresh = Path(td) / 'pose_fresh.quantization.cfg'
            dst_merged = Path(td) / 'pose_merged.quantization.cfg'
            src.write_text(raw_cfg, encoding='utf-8')

            written_fresh = convert_pose_hybrid.patch_quantization_cfg(
                src, dst_fresh, ['@/model.23/cv4.0/cv4.0.2/Conv:out0', 'kpt_0'], keep_existing=False
            )
            self.assertEqual(written_fresh, ['@/model.23/cv4.0/cv4.0.2/Conv:out0', 'kpt_0'])
            loaded_fresh, had12 = convert_pose_hybrid.load_cfg_yaml(dst_fresh)
            self.assertTrue(had12)
            self.assertEqual(loaded_fresh['custom_quantize_layers']['kpt_0'], 'float16')
            self.assertIn('@/model.0/conv/Conv:out0', loaded_fresh['quantize_parameters'])

            written_merged = convert_pose_hybrid.patch_quantization_cfg(
                src, dst_merged, ['kpt_0'], keep_existing=True
            )
            self.assertEqual(written_merged, ['@/model.0/conv/Conv:out0', 'kpt_0'])

    def test_board_engine_pose_skip_cache_cycle_and_reset(self):
        class _FakeRknnRunner:
            def __init__(self, outs):
                self.outs = outs
                self.calls = 0

            def inference(self, inputs, data_format=None):
                self.calls += 1
                return self.outs

            def release(self):
                return None

        empty_ph = _empty_phone_outputs()
        ph_with_phone = _empty_phone_outputs()
        _encode_dfl_cell(ph_with_phone[0], y=25, x=30, ltrb=(2, 2, 2, 2))
        ph_with_phone[1][0, 0, 25, 30] = 0.85

        pose_outs = _empty_pose_outputs()
        _encode_dfl_cell(pose_outs[3], y=15, x=15, ltrb=(5, 8, 5, 10))
        pose_outs[4][0, 0, 15, 15] = 0.90
        pose_outs[5][0, 0, 15, 15] = ((248.0 / 16.0) - 15) / 2.0
        pose_outs[5][0, 1, 15, 15] = ((160.0 / 16.0) - 15) / 2.0
        pose_outs[5][0, 2, 15, 15] = 3.0

        ph_runner = _FakeRknnRunner(ph_with_phone)
        ps_runner = _FakeRknnRunner(pose_outs)
        engine = ScenarioCBoardEngine(
            'dummy_phone.rknn',
            'dummy_pose.rknn',
            backend='rknn',
            conf_thr=0.40,
            pose_interval=3,
            _runners=(ph_runner, ps_runner),
        )
        frame = np.zeros((480, 640, 3), dtype=np.uint8)

        # 4 consecutive phone frames with pose_interval=3
        seq_calls = []
        seq_flags = []
        for _ in range(4):
            r = engine.infer_frame(frame, use_pose_cache=True)
            seq_calls.append(ps_runner.calls)
            seq_flags.append((r['pose_triggered'], r['pose_reused']))
            self.assertEqual(r['detections'][0]['class_name'], 'calling')
        self.assertEqual(seq_calls, [1, 1, 1, 2])
        self.assertEqual(seq_flags, [(True, False), (False, True), (False, True), (True, False)])

        # One no-phone frame clears cache; next phone frame runs pose immediately
        ph_runner.outs = empty_ph
        r_idle = engine.infer_frame(frame, use_pose_cache=True)
        self.assertEqual((r_idle['pose_triggered'], r_idle['pose_reused']), (False, False))
        self.assertEqual(ps_runner.calls, 2)

        ph_runner.outs = ph_with_phone
        r_next = engine.infer_frame(frame, use_pose_cache=True)
        self.assertEqual((r_next['pose_triggered'], r_next['pose_reused']), (True, False))
        self.assertEqual(ps_runner.calls, 3)

        # use_pose_cache=False forces fresh pose even inside interval
        r_fresh = engine.infer_frame(frame, use_pose_cache=False)
        self.assertEqual((r_fresh['pose_triggered'], r_fresh['pose_reused']), (True, False))
        self.assertEqual(ps_runner.calls, 4)
        engine.close()

    def test_letterbox_preprocessor_matches_stateless_and_handles_resize(self):
        rng = np.random.default_rng(42)
        pre = LetterboxPreprocessor(imgsz=640)
        for h, w in ((480, 640), (640, 480), (720, 1280), (640, 640)):
            with self.subTest(shape=(h, w)):
                bgr = rng.integers(0, 256, size=(h, w, 3), dtype=np.uint8)
                ref_rknn, ref_meta = prepare_rknn_input(bgr, imgsz=640)
                got_rknn, got_meta = pre.prepare_rknn(bgr)
                self.assertEqual(got_meta, ref_meta)
                self.assertTrue(np.array_equal(got_rknn, ref_rknn))

                ref_onnx, ref_ometa = prepare_onnx_input(bgr, imgsz=640)
                got_onnx, got_ometa = pre.prepare_onnx(bgr)
                self.assertEqual(got_ometa, ref_ometa)
                np.testing.assert_allclose(got_onnx, ref_onnx, atol=1e-6)

        # Steady-resolution calls reuse the exact same backing array
        f1 = np.full((480, 640, 3), 10, dtype=np.uint8)
        f2 = np.full((480, 640, 3), 20, dtype=np.uint8)
        # First switch from full white 640x640 so border pixels would fail if not refilled
        white_sq = np.full((640, 640, 3), 255, dtype=np.uint8)
        pre.prepare_rknn(white_sq)
        t1, _ = pre.prepare_rknn(f1)
        self.assertTrue(np.all(t1[0, :80] == 114))
        self.assertTrue(np.all(t1[0, 560:] == 114))
        buf_ptr = t1.ctypes.data
        t2, _ = pre.prepare_rknn(f2)
        self.assertEqual(t2.ctypes.data, buf_ptr)
        self.assertTrue(np.all(t2[0, 80:560] == 20))

    def test_engine_timing_breakdown_and_phone_displacement_refresh(self):
        class _FakeRknnRunner:
            def __init__(self, outs):
                self.outs = outs
                self.calls = 0

            def inference(self, inputs, data_format=None):
                self.calls += 1
                return self.outs

            def release(self):
                return None

        ph_pos_a = _empty_phone_outputs()
        _encode_dfl_cell(ph_pos_a[0], y=25, x=30, ltrb=(2, 2, 2, 2))
        ph_pos_a[1][0, 0, 25, 30] = 0.85

        # Move phone significantly across frame (> 0.75 * head_scale)
        ph_pos_b = _empty_phone_outputs()
        _encode_dfl_cell(ph_pos_b[0], y=45, x=60, ltrb=(2, 2, 2, 2))
        ph_pos_b[1][0, 0, 45, 60] = 0.85

        pose_outs = _empty_pose_outputs()
        _encode_dfl_cell(pose_outs[3], y=15, x=15, ltrb=(5, 8, 5, 10))
        pose_outs[4][0, 0, 15, 15] = 0.90
        pose_outs[5][0, 0, 15, 15] = ((248.0 / 16.0) - 15) / 2.0
        pose_outs[5][0, 1, 15, 15] = ((160.0 / 16.0) - 15) / 2.0
        pose_outs[5][0, 2, 15, 15] = 3.0

        ph_runner = _FakeRknnRunner(ph_pos_a)
        ps_runner = _FakeRknnRunner(pose_outs)
        engine = ScenarioCBoardEngine(
            'dummy_phone.rknn',
            'dummy_pose.rknn',
            backend='rknn',
            conf_thr=0.40,
            pose_interval=5,
            pose_refresh_dist_ratio=0.75,
            _runners=(ph_runner, ps_runner),
        )
        frame = np.zeros((480, 640, 3), dtype=np.uint8)

        r0 = engine.infer_frame(frame, use_pose_cache=True)
        self.assertEqual(r0['pose_refresh_reason'], 'cold')
        self.assertTrue(r0['pose_triggered'])
        self.assertEqual(ps_runner.calls, 1)
        expected_keys = {
            'prep_ms', 'phone_ms', 'phone_post_ms', 'pose_ms',
            'pose_post_ms', 'logic_ms', 'post_ms', 'total_ms',
        }
        self.assertEqual(set(r0['timing_ms'].keys()), expected_keys)

        r1 = engine.infer_frame(frame, use_pose_cache=True)
        self.assertEqual(r1['pose_refresh_reason'], 'cache')
        self.assertTrue(r1['pose_reused'])
        self.assertEqual(ps_runner.calls, 1)

        ph_runner.outs = ph_pos_b
        r2 = engine.infer_frame(frame, use_pose_cache=True)
        self.assertEqual(r2['pose_refresh_reason'], 'phone_moved')
        self.assertTrue(r2['pose_triggered'])
        self.assertEqual(ps_runner.calls, 2)

        r3 = engine.infer_frame(frame, use_pose_cache=True)
        self.assertEqual(r3['pose_refresh_reason'], 'cache')
        self.assertTrue(r3['pose_reused'])
        self.assertEqual(ps_runner.calls, 2)
        engine.close()

    def test_latest_frame_grabber_drops_stale_and_reconnects(self):
        fail_gate = threading.Event()
        stop_gate = threading.Event()
        created_caps = []

        class _FakeCap:
            def __init__(self, script):
                self._script = list(script)
                self._idx = 0
                self.released = False

            def read(self):
                if self._idx < len(self._script):
                    item = self._script[self._idx]
                    self._idx += 1
                    if item == 'WAIT_FAIL':
                        fail_gate.wait(timeout=2.0)
                        return False, None
                    return item
                stop_gate.wait(timeout=0.05)
                return True, np.full((8, 8, 3), 4, dtype=np.uint8)

            def release(self):
                self.released = True

        f1 = (True, np.full((8, 8, 3), 1, dtype=np.uint8))
        f2 = (True, np.full((8, 8, 3), 2, dtype=np.uint8))
        f3 = (True, np.full((8, 8, 3), 3, dtype=np.uint8))

        def _factory():
            if not created_caps:
                cap = _FakeCap([f1, f2, 'WAIT_FAIL', (False, None), (False, None)])
            else:
                cap = _FakeCap([f3])
            created_caps.append(cap)
            return cap

        grabber = LatestFrameGrabber(_factory, reconnect_failures=2, reconnect_delay_s=0.01)
        try:
            deadline = time.monotonic() + 2.0
            while grabber.stats()['dropped_frames'] < 1 and time.monotonic() < deadline:
                time.sleep(0.005)
            self.assertGreaterEqual(grabber.stats()['dropped_frames'], 1)

            seq, frame, _ = grabber.get_latest(0, timeout=2.0)
            self.assertIsNotNone(frame)
            self.assertEqual(int(frame[0, 0, 0]), 2)

            fail_gate.set()
            deadline = time.monotonic() + 2.0
            while grabber.stats()['reconnect_count'] < 1 and time.monotonic() < deadline:
                time.sleep(0.005)
            self.assertGreaterEqual(grabber.stats()['reconnect_count'], 1)

            seq2, frame2, _ = grabber.get_latest(seq, timeout=2.0)
            self.assertIsNotNone(frame2)
            self.assertGreater(seq2, seq)
            self.assertIn(int(frame2[0, 0, 0]), (3, 4))
        finally:
            stop_gate.set()
            grabber.stop()

        self.assertTrue(all(c.released for c in created_caps))

    def test_board_stream_state_and_async_mjpeg_encoder(self):
        class _FakeRknnRunner:
            def __init__(self, outs):
                self.outs = outs

            def inference(self, inputs, data_format=None):
                return self.outs

            def release(self):
                return None

        engine = ScenarioCBoardEngine(
            'dummy_phone.rknn',
            'dummy_pose.rknn',
            backend='rknn',
            _runners=(_FakeRknnRunner(_empty_phone_outputs()), _FakeRknnRunner(_empty_pose_outputs())),
        )
        state = BoardStreamState(engine, show_pose=False)
        self.assertFalse(state.has_stream_clients())
        self.assertEqual(state.register_stream(), 1)
        self.assertTrue(state.has_stream_clients())
        self.assertEqual(state.unregister_stream(), 0)
        self.assertFalse(state.has_stream_clients())

        state.update_status({'temporal': {}, 'timing_ms': {}})
        self.assertEqual(state.frame_seq, 1)
        self.assertEqual(state.jpeg_seq, 0)
        self.assertEqual(state.encoded_frames, 0)

        encoder = AsyncMjpegEncoder(state, max_fps=0.0, jpeg_quality=75)
        try:
            frame = np.zeros((120, 160, 3), dtype=np.uint8)
            res = engine.infer_frame(frame)
            encoder.submit(frame, res, show_pose=False, fps=18.5)
            with state.cond:
                ok = state.cond.wait_for(lambda: state.jpeg_seq >= 1, timeout=2.0)
            self.assertTrue(ok)
            self.assertIsNotNone(state.latest_jpeg)
            self.assertEqual(state.latest_jpeg[:2], b'\xff\xd8')
            self.assertEqual(state.encoded_frames, 1)
        finally:
            encoder.stop()
            engine.close()

    def test_letterbox_preprocessor_external_dma_buffer(self):
        dma_buf = np.zeros((1, 640, 640, 3), dtype=np.uint8)
        pre = LetterboxPreprocessor(imgsz=640, external_rknn_buf=dma_buf)

        white_sq = np.full((640, 640, 3), 255, dtype=np.uint8)
        out_sq, _ = pre.prepare_rknn(white_sq)
        self.assertEqual(out_sq.ctypes.data, dma_buf.ctypes.data)
        self.assertTrue(np.all(dma_buf == 255))

        bgr = np.full((480, 640, 3), 33, dtype=np.uint8)
        out_rect, meta = pre.prepare_rknn(bgr)
        self.assertEqual(out_rect.ctypes.data, dma_buf.ctypes.data)
        self.assertEqual(meta['pad_y'], 80)
        self.assertTrue(np.all(dma_buf[0, :80] == 114))
        self.assertTrue(np.all(dma_buf[0, 560:] == 114))
        self.assertTrue(np.all(dma_buf[0, 80:560] == 33))

        with self.assertRaises(ValueError):
            LetterboxPreprocessor(imgsz=640, external_rknn_buf=np.zeros((640, 640, 3), dtype=np.uint8))
        with self.assertRaises(ValueError):
            LetterboxPreprocessor(imgsz=640, external_rknn_buf=np.zeros((1, 640, 640, 3), dtype=np.float32))

    def test_engine_rknn_zc_backend_integration(self):
        class _FakeZcPair:
            def __init__(self):
                self.dma = np.zeros((1, 640, 640, 3), dtype=np.uint8)
                self.phone_calls = 0
                self.pose_calls = 0
                self.closed = False
                self.next_phone = [{'confidence': 0.85, 'xyxy': [232.0, 260.0, 264.0, 292.0]}]

            def phone_input_buffer(self):
                return self.dma

            def infer_phone(self, meta, conf_thr, nms_iou):
                self.phone_calls += 1
                self.last_rgb_center = self.dma[0, 320, 320].tolist()
                return list(self.next_phone), 45.2, 0.3

            def infer_pose_from_phone_input(self, meta, conf_thr, nms_iou):
                self.pose_calls += 1
                kxy = [[[0.0, 0.0] for _ in range(17)]]
                kcf = [[0.0 for _ in range(17)]]
                kxy[0][0] = [248.0, 160.0]
                kcf[0][0] = 0.95
                return [[168.0, 120.0, 328.0, 408.0]], [0.91], kxy, kcf, 55.4, 0.6

            def close(self):
                self.closed = True

        fake_zc = _FakeZcPair()
        engine = ScenarioCBoardEngine(
            'dummy_phone.rknn',
            'dummy_pose.rknn',
            backend='rknn_zc',
            pose_interval=3,
            pose_refresh_dist_ratio=0.75,
            _zc_pair=fake_zc,
        )
        try:
            # BGR (10, 20, 30) -> RGB (30, 20, 10) directly into fake_zc.dma
            frame = np.full((480, 640, 3), (10, 20, 30), dtype=np.uint8)
            r0 = engine.infer_frame(frame, use_pose_cache=True)
            self.assertEqual(fake_zc.last_rgb_center, [30, 20, 10])
            self.assertTrue(r0['pose_triggered'])
            self.assertEqual(r0['pose_refresh_reason'], 'cold')
            self.assertEqual(fake_zc.pose_calls, 1)
            self.assertAlmostEqual(r0['timing_ms']['phone_ms'], 45.2, places=1)
            self.assertAlmostEqual(r0['timing_ms']['pose_ms'], 55.4, places=1)

            r1 = engine.infer_frame(frame, use_pose_cache=True)
            self.assertTrue(r1['pose_reused'])
            self.assertEqual(r1['pose_refresh_reason'], 'cache')
            self.assertEqual(fake_zc.pose_calls, 1)

            # Large jump triggers immediate pose refresh even inside pose_interval=3
            fake_zc.next_phone = [{'confidence': 0.85, 'xyxy': [480.0, 360.0, 512.0, 392.0]}]
            r2 = engine.infer_frame(frame, use_pose_cache=True)
            self.assertTrue(r2['pose_triggered'])
            self.assertEqual(r2['pose_refresh_reason'], 'phone_moved')
            self.assertEqual(fake_zc.pose_calls, 2)
        finally:
            engine.close()
        self.assertTrue(fake_zc.closed)

    def test_board_launch_scripts_and_bundle_packaging(self):
        deploy_dir = Path(__file__).resolve().parents[1] / 'deploy_rknn'
        board_service = deploy_dir / 'board' / 'board_service.sh'
        board_ctl = deploy_dir / 'board_ctl.sh'
        bundle_script = deploy_dir / 'prepare_board_bundle.py'

        for script in (board_service, board_ctl):
            self.assertTrue(script.is_file(), f'Missing script: {script}')
            self.assertTrue(os.access(script, os.X_OK), f'Script not executable: {script}')
            syntax = subprocess.run(['bash', '-n', str(script)], capture_output=True, text=True, check=False)
            self.assertEqual(syntax.returncode, 0, f'bash -n failed for {script}: {syntax.stderr}')
            help_res = subprocess.run(['bash', str(script), '--help'], capture_output=True, text=True, check=False)
            self.assertEqual(help_res.returncode, 0, f'--help failed for {script}: {help_res.stderr}')

        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / 'taishanpi_board_app'
            res = subprocess.run(
                [sys.executable, str(bundle_script), '--output', str(out_dir)],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(res.returncode, 0, f'prepare_board_bundle failed: {res.stderr}\n{res.stdout}')

            packaged_script = out_dir / 'board_service.sh'
            self.assertTrue(packaged_script.is_file())
            self.assertTrue(os.access(packaged_script, os.X_OK))

            zip_path = out_dir.with_suffix('.zip')
            self.assertTrue(zip_path.is_file())
            with zipfile.ZipFile(zip_path, 'r') as zf:
                self.assertIn('taishanpi_board_app/board_service.sh', zf.namelist())
                self.assertIsNone(zf.testzip())


if __name__ == '__main__':
    unittest.main()
