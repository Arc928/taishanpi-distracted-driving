"""Dual-backend (RKNNLite / ONNXRuntime) Scenario C inference engine for TaishanPi."""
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
    from temporal import TemporalAlertTracker  # type: ignore[import-not-found]
else:
    _BASE = _HERE.parent.parent
    if str(_BASE) not in sys.path:
        sys.path.insert(0, str(_BASE))
    from core.scenario_c import (
        classify_phones_with_pose,
        extract_primary_person_from_arrays,
        person_overlay,
    )
    from deploy_rknn.board.rknn_zc import RknnZeroCopyPair, is_rknn_zc_available
    from deploy_rknn.rknn_postprocess import (
        LetterboxPreprocessor,
        decode_phone_outputs,
        decode_pose_outputs,
    )
    from deploy_rknn.temporal import TemporalAlertTracker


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
    """On-demand two-stage Scenario C detector + temporal alert debouncer."""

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
    ) -> None:
        if pose_interval < 1:
            raise ValueError(f'pose_interval must be >= 1, got {pose_interval}')
        if pose_refresh_dist_ratio < 0.0:
            raise ValueError(f'pose_refresh_dist_ratio must be >= 0, got {pose_refresh_dist_ratio}')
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

    def _run_model(self, runner, tensor: np.ndarray) -> list[np.ndarray]:
        if self.backend == 'rknn':
            return runner.inference(inputs=[tensor], data_format=['nhwc'])
        input_name = runner.get_inputs()[0].name
        return runner.run(None, {input_name: tensor})

    def reset_pose_cache(self) -> None:
        """Clear cached primary-driver pose geometry."""
        with self._lock:
            self._clear_pose_cache_unlocked()

    def _clear_pose_cache_unlocked(self) -> None:
        self._cached_person = None
        self._cached_person_shape = None
        self._cached_phone_center = None
        self._pose_cache_age = 0

    def infer_frame(
        self,
        bgr: np.ndarray,
        update_temporal: bool = True,
        conf_thr: float | None = None,
        require_wrist: bool | None = None,
        use_pose_cache: bool = True,
        pose_interval: int | None = None,
    ) -> dict:
        """Run Stage-1 phone detector and on-demand Stage-2 pose + Scenario C geometry."""
        active_conf = self.conf_thr if conf_thr is None else float(conf_thr)
        active_wrist = self.require_wrist if require_wrist is None else bool(require_wrist)
        active_interval = self.pose_interval if pose_interval is None else int(pose_interval)
        if active_interval < 1:
            raise ValueError(f'pose_interval must be >= 1, got {active_interval}')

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

            t_logic0 = time.perf_counter()
            sc_out = classify_phones_with_pose(
                phone_boxes, person, conf_thr=active_conf, require_wrist=active_wrist
            )
            temporal = (
                self.tracker.update(sc_out['detections'])
                if update_temporal
                else {
                    'active': False,
                    'label': None,
                    'frame_label': None,
                    'hit_count': 0,
                    'window_len': 0,
                    'window_size': self.tracker.window_size,
                    'hit_ratio': 0.0,
                    'calling_hits': 0,
                    'texting_hits': 0,
                }
            )
            logic_ms = (time.perf_counter() - t_logic0) * 1000.0

        post_ms = phone_post_ms + pose_post_ms + logic_ms
        total_ms = (time.perf_counter() - t0) * 1000.0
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
            'temporal': temporal,
            'timing_ms': {
                'prep_ms': round(prep_ms, 2),
                'phone_ms': round(phone_ms, 2),
                'phone_post_ms': round(phone_post_ms, 2),
                'pose_ms': round(pose_ms, 2),
                'pose_post_ms': round(pose_post_ms, 2),
                'logic_ms': round(logic_ms, 2),
                'post_ms': round(post_ms, 2),
                'total_ms': round(total_ms, 2),
            },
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


def draw_overlay(
    bgr: np.ndarray,
    result: dict,
    show_pose: bool = False,
    fps: float | None = None,
) -> np.ndarray:
    """Draw detections, optional pose geometry, and temporal alert banner onto a BGR copy."""
    canvas = bgr.copy()
    h, w = canvas.shape[:2]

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

    temporal = result.get('temporal', {})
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
    cv2.putText(canvas, info, (10, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (255, 255, 255), 2)
    return canvas
