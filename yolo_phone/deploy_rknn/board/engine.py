"""Dual-backend (RKNNLite / ONNXRuntime) Scenario C + Phase 4A Face DMS inference engine for TaishanPi."""
from __future__ import annotations

import math
import sys
import threading
import time
from pathlib import Path

import cv2
import numpy as np

_HERE = Path(__file__).resolve().parent
if (_HERE / 'rknn_postprocess.py').is_file():
    if str(_HERE) not in sys.path:
        sys.path.insert(0, str(_HERE))
    from face_metrics import (  # type: ignore[import-not-found]
        extract_face_metrics,
        face_overlay,
        public_face_metrics,
    )
    from face_postprocess import (  # type: ignore[import-not-found]
        decode_landmark106_outputs,
        decode_retinaface_outputs,
        face_box_from_landmarks,
        pick_primary_face,
        prepare_landmark_crop,
        prepare_landmark_onnx,
        prepare_landmark_rknn,
        prepare_retinaface_onnx,
        prepare_retinaface_rknn,
    )
    from rknn_postprocess import (  # type: ignore[import-not-found]
        LetterboxPreprocessor,
        decode_phone_outputs,
        decode_pose_outputs,
    )
    from rknn_zc import RknnZeroCopyPair, is_rknn_zc_available  # type: ignore[import-not-found]
    from scenario_c import (  # type: ignore[import-not-found]
        classify_phones_with_pose,
        extract_primary_person_from_arrays,
        person_overlay,
    )
    from temporal import DmsTemporalTracker, TemporalAlertTracker  # type: ignore[import-not-found]
else:
    _BASE = _HERE.parent.parent
    if str(_BASE) not in sys.path:
        sys.path.insert(0, str(_BASE))
    from core.face_metrics import (
        extract_face_metrics,
        face_overlay,
        public_face_metrics,
    )
    from core.scenario_c import (
        classify_phones_with_pose,
        extract_primary_person_from_arrays,
        person_overlay,
    )
    from deploy_rknn.board.rknn_zc import RknnZeroCopyPair, is_rknn_zc_available
    from deploy_rknn.face_postprocess import (
        decode_landmark106_outputs,
        decode_retinaface_outputs,
        face_box_from_landmarks,
        pick_primary_face,
        prepare_landmark_crop,
        prepare_landmark_onnx,
        prepare_landmark_rknn,
        prepare_retinaface_onnx,
        prepare_retinaface_rknn,
    )
    from deploy_rknn.rknn_postprocess import (
        LetterboxPreprocessor,
        decode_phone_outputs,
        decode_pose_outputs,
    )
    from deploy_rknn.temporal import DmsTemporalTracker, TemporalAlertTracker


def _load_rknnlite(model_path: Path):
    from rknnlite.api import RKNNLite

    rknn = RKNNLite(verbose=False)
    ret = rknn.load_rknn(str(model_path))
    if ret not in (0, None):
        raise RuntimeError(f'RKNNLite.load_rknn failed ({ret}) for {model_path}')
    ret = rknn.init_runtime()
    if ret not in (0, None):
        raise RuntimeError(f'RKNNLite.init_runtime failed ({ret}) for {model_path}')
    return rknn


def _load_onnx(model_path: Path):
    import onnxruntime as ort

    return ort.InferenceSession(str(model_path), providers=['CPUExecutionProvider'])


def resolve_backend(phone_model_path: Path, pose_model_path: Path, backend: str = 'auto') -> str:
    """Resolve inference backend ('rknn_zc', 'rknn', or 'onnx') from explicit choice or model suffixes."""
    if backend in ('rknn_zc', 'rknn', 'onnx'):
        return backend
    if backend != 'auto':
        raise ValueError(f'Unsupported backend: {backend}')
    suffixes = {phone_model_path.suffix.lower(), pose_model_path.suffix.lower()}
    if suffixes == {'.rknn'}:
        return 'rknn_zc' if is_rknn_zc_available() else 'rknn'
    if suffixes == {'.onnx'}:
        return 'onnx'
    raise ValueError(f'Cannot auto-detect single backend for suffixes {sorted(suffixes)}; pass --backend')


class ScenarioCBoardEngine:
    """On-demand two-stage Scenario C detector + optional Phase 4A face DMS + temporal tracker."""

    def __init__(
        self,
        phone_model_path: str | Path,
        pose_model_path: str | Path,
        backend: str = 'auto',
        conf_thr: float = 0.40,
        pose_conf_thr: float = 0.25,
        nms_iou: float = 0.50,
        require_wrist: bool = False,
        imgsz: int = 640,
        pose_interval: int = 1,
        pose_refresh_dist_ratio: float = 0.75,
        window_size: int = 8,
        trigger_ratio: float = 0.5,
        release_ratio: float = 0.25,
        min_hits: int = 3,
        _runners: tuple | None = None,
        _zc_pair=None,
        face_det_model_path: str | Path | None = None,
        face_lmk_model_path: str | Path | None = None,
        face_conf_thr: float = 0.50,
        face_nms_iou: float = 0.40,
        face_interval: int = 2,
        dms_warmup_s: float = 3.0,
        dms_min_calib_samples: int = 12,
        _face_runners: tuple | None = None,
    ) -> None:
        if pose_interval < 1:
            raise ValueError(f'pose_interval must be >= 1, got {pose_interval}')
        if pose_refresh_dist_ratio < 0.0:
            raise ValueError(f'pose_refresh_dist_ratio must be >= 0, got {pose_refresh_dist_ratio}')
        if face_interval < 1:
            raise ValueError(f'face_interval must be >= 1, got {face_interval}')
        if _face_runners is None and (face_det_model_path is None) != (face_lmk_model_path is None):
            raise ValueError('Both face_det_model_path and face_lmk_model_path must be set together')

        self.phone_model_path = Path(phone_model_path)
        self.pose_model_path = Path(pose_model_path)
        self.backend = resolve_backend(self.phone_model_path, self.pose_model_path, backend)
        self.conf_thr = float(conf_thr)
        self.pose_conf_thr = float(pose_conf_thr)
        self.nms_iou = float(nms_iou)
        self.require_wrist = bool(require_wrist)
        self.imgsz = int(imgsz)
        self.pose_interval = int(pose_interval)
        self.pose_refresh_dist_ratio = float(pose_refresh_dist_ratio)
        self._lock = threading.Lock()
        self._cached_person: dict | None = None
        self._cached_person_shape: tuple[int, int] | None = None
        self._cached_phone_center: tuple[float, float] | None = None
        self._pose_cache_age: int = 0
        self.tracker = TemporalAlertTracker(
            window_size=window_size,
            trigger_ratio=trigger_ratio,
            release_ratio=release_ratio,
            min_hits=min_hits,
        )

        self._phone_runner = None
        self._pose_runner = None
        self._zc_pair = None
        external_rknn_buf = None
        if self.backend == 'rknn_zc':
            self._zc_pair = _zc_pair if _zc_pair is not None else RknnZeroCopyPair(
                self.phone_model_path, self.pose_model_path
            )
            external_rknn_buf = self._zc_pair.phone_input_buffer()
        elif _runners is not None:
            self._phone_runner, self._pose_runner = _runners
        elif self.backend == 'rknn':
            self._phone_runner = _load_rknnlite(self.phone_model_path)
            self._pose_runner = _load_rknnlite(self.pose_model_path)
        else:
            self._phone_runner = _load_onnx(self.phone_model_path)
            self._pose_runner = _load_onnx(self.pose_model_path)
        self._preprocessor = LetterboxPreprocessor(
            imgsz=self.imgsz, external_rknn_buf=external_rknn_buf
        )

        # Optional Phase 4A face DMS branch
        self.face_det_model_path = Path(face_det_model_path) if face_det_model_path is not None else None
        self.face_lmk_model_path = Path(face_lmk_model_path) if face_lmk_model_path is not None else None
        self.face_conf_thr = float(face_conf_thr)
        self.face_nms_iou = float(face_nms_iou)
        self.face_interval = int(face_interval)
        self._face_det_runner = None
        self._face_lmk_runner = None
        self._face_det_is_rknn = False
        self._face_lmk_is_rknn = False
        self._cached_face_box: list[float] | None = None
        self._cached_face_conf: float = 0.0
        self._cached_face_shape: tuple[int, int] | None = None
        self._face_det_age: int = 0
        self.dms_tracker: DmsTemporalTracker | None = None

        if _face_runners is not None:
            self._face_det_runner, self._face_lmk_runner = _face_runners
            self._face_det_is_rknn = (
                self.face_det_model_path is not None and self.face_det_model_path.suffix.lower() == '.rknn'
            )
            self._face_lmk_is_rknn = (
                self.face_lmk_model_path is not None and self.face_lmk_model_path.suffix.lower() == '.rknn'
            )
        elif self.face_det_model_path is not None and self.face_lmk_model_path is not None:
            self._face_det_is_rknn = self.face_det_model_path.suffix.lower() == '.rknn'
            self._face_lmk_is_rknn = self.face_lmk_model_path.suffix.lower() == '.rknn'
            self._face_det_runner = (
                _load_rknnlite(self.face_det_model_path)
                if self._face_det_is_rknn
                else _load_onnx(self.face_det_model_path)
            )
            self._face_lmk_runner = (
                _load_rknnlite(self.face_lmk_model_path)
                if self._face_lmk_is_rknn
                else _load_onnx(self.face_lmk_model_path)
            )

        self.has_face_dms = self._face_det_runner is not None and self._face_lmk_runner is not None
        if self.has_face_dms:
            self.dms_tracker = DmsTemporalTracker(
                window_size=window_size,
                trigger_ratio=trigger_ratio,
                release_ratio=release_ratio,
                min_hits=min_hits,
                warmup_s=dms_warmup_s,
                min_calib_samples=dms_min_calib_samples,
            )

    def _run_model(self, runner, tensor: np.ndarray, force_rknn: bool | None = None) -> list[np.ndarray]:
        is_rknn = (self.backend == 'rknn') if force_rknn is None else bool(force_rknn)
        if is_rknn:
            return runner.inference(inputs=[tensor], data_format=['nhwc'])
        input_name = runner.get_inputs()[0].name
        return runner.run(None, {input_name: tensor})

    def reset_pose_cache(self) -> None:
        """Clear cached primary-driver pose geometry."""
        with self._lock:
            self._clear_pose_cache_unlocked()

    def reset_face_cache(self) -> None:
        """Clear cached face tracking box."""
        with self._lock:
            self._clear_face_cache_unlocked()

    def reset_dms(self) -> None:
        """Reset all temporal trackers and caches (preserving baseline calibration)."""
        with self._lock:
            self.tracker.reset()
            if self.dms_tracker is not None:
                self.dms_tracker.reset()
            self._clear_pose_cache_unlocked()
            self._clear_face_cache_unlocked()

    def recalibrate_face(self) -> None:
        """Restart per-driver baseline calibration and clear all temporal trackers."""
        with self._lock:
            self.tracker.reset()
            if self.dms_tracker is not None:
                self.dms_tracker.recalibrate()
            self._clear_pose_cache_unlocked()
            self._clear_face_cache_unlocked()

    def _clear_pose_cache_unlocked(self) -> None:
        self._cached_person = None
        self._cached_person_shape = None
        self._cached_phone_center = None
        self._pose_cache_age = 0

    def _clear_face_cache_unlocked(self) -> None:
        self._cached_face_box = None
        self._cached_face_conf = 0.0
        self._cached_face_shape = None
        self._face_det_age = 0

    def infer_frame(
        self,
        bgr: np.ndarray,
        update_temporal: bool = True,
        conf_thr: float | None = None,
        require_wrist: bool | None = None,
        use_pose_cache: bool = True,
        pose_interval: int | None = None,
        enable_face: bool = True,
        face_interval: int | None = None,
        now: float | None = None,
    ) -> dict:
        """Run Stage-1 phone detector, on-demand Stage-2 pose, and optional Phase 4A face DMS."""
        active_conf = self.conf_thr if conf_thr is None else float(conf_thr)
        active_wrist = self.require_wrist if require_wrist is None else bool(require_wrist)
        active_interval = self.pose_interval if pose_interval is None else int(pose_interval)
        active_face_interval = self.face_interval if face_interval is None else int(face_interval)
        if active_interval < 1:
            raise ValueError(f'pose_interval must be >= 1, got {active_interval}')
        if active_face_interval < 1:
            raise ValueError(f'face_interval must be >= 1, got {active_face_interval}')

        t0 = time.perf_counter()
        frame_shape = (int(bgr.shape[0]), int(bgr.shape[1]))

        with self._lock:
            t_prep0 = time.perf_counter()
            if self.backend in ('rknn', 'rknn_zc'):
                tensor, meta = self._preprocessor.prepare_rknn(bgr)
            else:
                tensor, meta = self._preprocessor.prepare_onnx(bgr)
            prep_ms = (time.perf_counter() - t_prep0) * 1000.0

            if self.backend == 'rknn_zc':
                phone_boxes, phone_ms, phone_post_ms = self._zc_pair.infer_phone(
                    meta, active_conf, self.nms_iou
                )
            else:
                t_ph0 = time.perf_counter()
                phone_outputs = self._run_model(self._phone_runner, tensor)
                phone_ms = (time.perf_counter() - t_ph0) * 1000.0

                t_ph_post0 = time.perf_counter()
                phone_boxes = decode_phone_outputs(
                    phone_outputs, meta, conf_thr=active_conf, nms_iou=self.nms_iou
                )
                phone_post_ms = (time.perf_counter() - t_ph_post0) * 1000.0

            pose_triggered = False
            pose_reused = False
            pose_refresh_reason = 'idle'
            person = None
            pose_ms = 0.0
            pose_post_ms = 0.0
            if not phone_boxes:
                self._clear_pose_cache_unlocked()
            else:
                p0 = phone_boxes[0]['xyxy']
                cur_center = (
                    0.5 * (float(p0[0]) + float(p0[2])),
                    0.5 * (float(p0[1]) + float(p0[3])),
                )
                had_cache = (
                    self._cached_person is not None
                    and self._cached_person_shape == frame_shape
                )
                phone_moved = False
                if had_cache and self.pose_refresh_dist_ratio > 0.0 and self._cached_phone_center is not None:
                    dist = math.hypot(
                        cur_center[0] - self._cached_phone_center[0],
                        cur_center[1] - self._cached_phone_center[1],
                    )
                    phone_moved = dist > (
                        self.pose_refresh_dist_ratio * float(self._cached_person['head_scale'])
                    )

                can_reuse = (
                    use_pose_cache
                    and active_interval > 1
                    and had_cache
                    and self._pose_cache_age < active_interval
                    and not phone_moved
                )
                if can_reuse:
                    person = self._cached_person
                    self._pose_cache_age += 1
                    pose_reused = True
                    pose_refresh_reason = 'cache'
                else:
                    if not had_cache or not use_pose_cache or active_interval <= 1:
                        pose_refresh_reason = 'cold'
                    elif phone_moved:
                        pose_refresh_reason = 'phone_moved'
                    else:
                        pose_refresh_reason = 'interval'
                    pose_triggered = True
                    if self.backend == 'rknn_zc':
                        p_boxes, p_confs, p_kxy, p_kcf, pose_ms, c_post_ms = (
                            self._zc_pair.infer_pose_from_phone_input(
                                meta, self.pose_conf_thr, self.nms_iou
                            )
                        )
                        t_ex0 = time.perf_counter()
                        person = extract_primary_person_from_arrays(
                            p_boxes, p_confs, p_kxy, p_kcf, min_person_conf=self.pose_conf_thr
                        )
                        pose_post_ms = c_post_ms + (time.perf_counter() - t_ex0) * 1000.0
                    else:
                        t_ps0 = time.perf_counter()
                        pose_outputs = self._run_model(self._pose_runner, tensor)
                        pose_ms = (time.perf_counter() - t_ps0) * 1000.0

                        t_ps_post0 = time.perf_counter()
                        p_boxes, p_confs, p_kxy, p_kcf = decode_pose_outputs(
                            pose_outputs, meta, conf_thr=self.pose_conf_thr, nms_iou=self.nms_iou
                        )
                        person = extract_primary_person_from_arrays(
                            p_boxes, p_confs, p_kxy, p_kcf, min_person_conf=self.pose_conf_thr
                        )
                        pose_post_ms = (time.perf_counter() - t_ps_post0) * 1000.0
                    if person is not None:
                        self._cached_person = person
                        self._cached_person_shape = frame_shape
                        self._pose_cache_age = 1
                        self._cached_phone_center = cur_center
                    else:
                        self._clear_pose_cache_unlocked()

            # Optional Phase 4A Face DMS inference
            face_det_ms = 0.0
            face_lmk_ms = 0.0
            face_used_cache = False
            face_metrics = None
            if self.has_face_dms and enable_face:
                had_face_cache = (
                    use_pose_cache
                    and active_face_interval > 1
                    and self._cached_face_box is not None
                    and self._cached_face_shape == frame_shape
                    and self._face_det_age < active_face_interval
                )
                face_box: list[float] | None = None
                face_conf = 0.0
                if had_face_cache:
                    face_box = self._cached_face_box
                    face_conf = self._cached_face_conf
                    self._face_det_age += 1
                    face_used_cache = True
                else:
                    t_fd0 = time.perf_counter()
                    rf_tensor, rf_meta = (
                        prepare_retinaface_rknn(bgr)
                        if self._face_det_is_rknn
                        else prepare_retinaface_onnx(bgr)
                    )
                    rf_outs = self._run_model(self._face_det_runner, rf_tensor, force_rknn=self._face_det_is_rknn)
                    faces = decode_retinaface_outputs(
                        rf_outs, rf_meta, conf_thr=self.face_conf_thr, nms_iou=self.face_nms_iou
                    )
                    face = pick_primary_face(faces, prefer_box=self._cached_face_box)
                    face_det_ms = (time.perf_counter() - t_fd0) * 1000.0
                    if face is not None:
                        face_box = face['xyxy']
                        face_conf = float(face['confidence'])
                        self._cached_face_box = face_box
                        self._cached_face_conf = face_conf
                        self._cached_face_shape = frame_shape
                        self._face_det_age = 1
                    else:
                        self._clear_face_cache_unlocked()

                if face_box is not None:
                    t_fl0 = time.perf_counter()
                    crop_bgr, _, IM = prepare_landmark_crop(bgr, face_box)
                    lmk_tensor = (
                        prepare_landmark_rknn(crop_bgr)
                        if self._face_lmk_is_rknn
                        else prepare_landmark_onnx(crop_bgr)
                    )
                    lmk_outs = self._run_model(self._face_lmk_runner, lmk_tensor, force_rknn=self._face_lmk_is_rknn)
                    lmk106 = decode_landmark106_outputs(lmk_outs, IM)
                    face_metrics = extract_face_metrics(
                        face_box,
                        lmk106,
                        img_w=frame_shape[1],
                        img_h=frame_shape[0],
                        conf=face_conf,
                    )
                    face_lmk_ms = (time.perf_counter() - t_fl0) * 1000.0
                    if face_metrics['pose_ok'] and use_pose_cache:
                        self._cached_face_box = face_box_from_landmarks(
                            lmk106, frame_shape[1], frame_shape[0]
                        )
                    elif not face_metrics['pose_ok']:
                        self._clear_face_cache_unlocked()

            t_logic0 = time.perf_counter()
            sc_out = classify_phones_with_pose(
                phone_boxes, person, conf_thr=active_conf, require_wrist=active_wrist
            )
            if update_temporal:
                if self.dms_tracker is not None and enable_face:
                    temporal = self.dms_tracker.update(
                        sc_out['detections'],
                        face_metrics=face_metrics,
                        person_detected=sc_out['person_detected'],
                        now=now,
                    )
                else:
                    temporal = self.tracker.update(sc_out['detections'])
            else:
                temporal = {
                    'active': False,
                    'label': None,
                    'active_alerts': [],
                    'frame_label': None,
                    'hit_count': 0,
                    'window_len': 0,
                    'window_size': self.tracker.window_size,
                    'hit_ratio': 0.0,
                    'calling_hits': 0,
                    'texting_hits': 0,
                }
            logic_ms = (time.perf_counter() - t_logic0) * 1000.0

        post_ms = phone_post_ms + pose_post_ms + logic_ms
        total_ms = (time.perf_counter() - t0) * 1000.0
        timing_ms = {
            'prep_ms': round(prep_ms, 2),
            'phone_ms': round(phone_ms, 2),
            'phone_post_ms': round(phone_post_ms, 2),
            'pose_ms': round(pose_ms, 2),
            'pose_post_ms': round(pose_post_ms, 2),
            'logic_ms': round(logic_ms, 2),
            'post_ms': round(post_ms, 2),
            'total_ms': round(total_ms, 2),
        }
        if self.has_face_dms:
            timing_ms['face_det_ms'] = round(face_det_ms, 2)
            timing_ms['face_lmk_ms'] = round(face_lmk_ms, 2)
        return {
            'width': int(bgr.shape[1]),
            'height': int(bgr.shape[0]),
            'backend': self.backend,
            'raw_phone_count': sc_out['raw_phone_count'],
            'driver_phone_count': sc_out['driver_phone_count'],
            'person_detected': sc_out['person_detected'],
            'pose_triggered': pose_triggered,
            'pose_reused': pose_reused,
            'pose_refresh_reason': pose_refresh_reason,
            'detections': sc_out['detections'],
            'pose_overlay': person_overlay(person),
            'face_dms_enabled': bool(self.has_face_dms and enable_face),
            'face_detected': face_metrics is not None,
            'face_used_cache': face_used_cache,
            'face_metrics': public_face_metrics(face_metrics),
            'face_overlay': face_overlay(face_metrics),
            'temporal': temporal,
            'timing_ms': timing_ms,
        }

    def close(self) -> None:
        """Release underlying RKNNLite or zero-copy NPU resources."""
        if self._zc_pair is not None:
            self._zc_pair.close()
            self._zc_pair = None
        if self.backend == 'rknn':
            for runner in (self._phone_runner, self._pose_runner):
                if hasattr(runner, 'release'):
                    runner.release()
        if self._face_det_is_rknn and hasattr(self._face_det_runner, 'release'):
            self._face_det_runner.release()
        if self._face_lmk_is_rknn and hasattr(self._face_lmk_runner, 'release'):
            self._face_lmk_runner.release()


def _draw_poly(canvas: np.ndarray, pts: list[list[float]], color: tuple[int, int, int], closed: bool = True) -> None:
    if not pts:
        return
    arr = np.round(np.asarray(pts, dtype=np.float32)).astype(np.int32).reshape(-1, 1, 2)
    cv2.polylines(canvas, [arr], closed, color, 1, cv2.LINE_AA)


def draw_overlay(
    bgr: np.ndarray,
    result: dict,
    show_pose: bool = False,
    fps: float | None = None,
    show_face: bool = True,
) -> np.ndarray:
    """Draw phone detections, optional pose geometry, optional face DMS overlay, and alert banner."""
    canvas = bgr.copy()
    h, w = canvas.shape[:2]

    temporal = result.get('temporal', {})
    fatigue = temporal.get('fatigue') or {}
    distraction = temporal.get('distraction') or {}

    if show_face and result.get('face_overlay'):
        fov = result['face_overlay']
        fx1, fy1, fx2, fy2 = [int(round(v)) for v in fov['face_box']]
        cv2.rectangle(canvas, (fx1, fy1), (fx2, fy2), (180, 210, 60), 1)
        eye_color = (50, 70, 255) if fatigue.get('is_eye_closed') else (255, 220, 60)
        mouth_color = (0, 165, 255) if (fatigue.get('is_yawning') or distraction.get('mouth_active')) else (90, 225, 130)
        _draw_poly(canvas, fov.get('left_eye', []), eye_color, closed=True)
        _draw_poly(canvas, fov.get('right_eye', []), eye_color, closed=True)
        _draw_poly(canvas, fov.get('mouth_outer', []), mouth_color, closed=True)

    if show_pose and result.get('pose_overlay'):
        ov = result['pose_overlay']
        hx1, hy1, hx2, hy2 = [int(round(v)) for v in ov['head_box']]
        cv2.rectangle(canvas, (hx1, hy1), (hx2, hy2), (255, 220, 60), 1)
        for px, py in ov.get('head_pts', []):
            cv2.circle(canvas, (int(round(px)), int(round(py))), 3, (255, 220, 60), -1)
        for wx, wy in ov.get('wrist_pts', []):
            cv2.circle(canvas, (int(round(wx)), int(round(wy))), 4, (80, 230, 120), -1)

    for det in result.get('detections', []):
        x1, y1, x2, y2 = [int(round(v)) for v in det['xyxy']]
        cls_name = det['class_name']
        color = (40, 60, 255) if cls_name == 'calling' else (0, 165, 255)
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2)
        tag = f"{cls_name} {det['confidence']:.2f}"
        (tw, th), _ = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
        ty = max(th + 8, y1)
        cv2.rectangle(canvas, (x1, ty - th - 8), (x1 + tw + 8, ty), color, -1)
        cv2.putText(canvas, tag, (x1 + 4, ty - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)

    timing = result.get('timing_ms', {})
    banner_color = (40, 50, 210) if temporal.get('active') else (35, 45, 55)
    cv2.rectangle(canvas, (0, 0), (w, 34), banner_color, -1)

    status = f"ALERT: {temporal['label'].upper()}" if temporal.get('active') and temporal.get('label') else 'SAFE'
    fps_text = f' | {fps:.1f} FPS' if fps is not None else ''
    if result.get('pose_triggered'):
        pose_tag = f"+pose {timing.get('pose_ms', 0.0):.0f}"
    elif result.get('pose_reused'):
        pose_tag = 'pose:cache'
    else:
        pose_tag = 'pose:idle'
    info = (
        f"{status} [{temporal.get('hit_count', 0)}/{temporal.get('window_size', 0)}] | "
        f"ph {timing.get('phone_ms', 0.0):.0f}ms {pose_tag}{fps_text}"
    )
    cv2.putText(canvas, info, (10, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)

    if show_face and (result.get('face_metrics') or temporal.get('baseline')):
        fm = result.get('face_metrics') or {}
        base = temporal.get('baseline') or {}
        cal_tag = 'CAL OK' if base.get('calibrated') else f"CAL {int(round(100 * float(base.get('progress', 0.0))))}%"
        ear_s = f"{fm['ear']:.2f}" if fm.get('ear') is not None else '--'
        mar_s = f"{fm['mar']:.2f}" if fm.get('mar') is not None else '--'
        yaw_s = f"{fm['yaw_deg']:+.0f}" if fm.get('yaw_deg') is not None else '--'
        pit_s = f"{fm['pitch_deg']:+.0f}" if fm.get('pitch_deg') is not None else '--'
        per_s = f"{int(round(100 * float(fatigue.get('perclos', 0.0))))}%"
        cv2.rectangle(canvas, (0, h - 26), (w, h), (25, 32, 42), -1)
        hud = f"{cal_tag} | EAR {ear_s} MAR {mar_s} PERCLOS {per_s} | Yaw {yaw_s} Pitch {pit_s}"
        cv2.putText(canvas, hud, (10, h - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (215, 230, 245), 1, cv2.LINE_AA)

    return canvas
