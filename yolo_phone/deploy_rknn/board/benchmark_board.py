#!/usr/bin/env python3
"""Benchmark TaishanPi preprocessing speedup and end-to-end RKNN stage latency."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

_HERE = Path(__file__).resolve().parent
if (_HERE / 'rknn_postprocess.py').is_file():
    if str(_HERE) not in sys.path:
        sys.path.insert(0, str(_HERE))
    from engine import ScenarioCBoardEngine  # noqa: E402
    from rknn_postprocess import LetterboxPreprocessor, prepare_rknn_input  # noqa: E402
else:
    _BASE = _HERE.parent.parent
    if str(_BASE) not in sys.path:
        sys.path.insert(0, str(_BASE))
    from deploy_rknn.board.engine import ScenarioCBoardEngine  # noqa: E402
    from deploy_rknn.rknn_postprocess import LetterboxPreprocessor, prepare_rknn_input  # noqa: E402


def _summarize(values: list[float]) -> dict:
    arr = np.asarray(values, dtype=np.float64)
    return {
        'mean': round(float(arr.mean()), 2),
        'p50': round(float(np.percentile(arr, 50)), 2),
        'p95': round(float(np.percentile(arr, 95)), 2),
        'min': round(float(arr.min()), 2),
        'max': round(float(arr.max()), 2),
    }


def benchmark_preprocessing(iters: int = 100, imgsz: int = 640) -> dict:
    """Compare stateless prepare_rknn_input vs reusable LetterboxPreprocessor across resolutions."""
    results: dict = {}
    for h, w in ((480, 640), (720, 1280)):
        img = np.random.randint(0, 255, (h, w, 3), dtype=np.uint8)
        pre = LetterboxPreprocessor(imgsz=imgsz)
        # Warmup
        for _ in range(5):
            prepare_rknn_input(img, imgsz=imgsz)
            pre.prepare_rknn(img)

        t_old: list[float] = []
        for _ in range(iters):
            t0 = time.perf_counter()
            prepare_rknn_input(img, imgsz=imgsz)
            t_old.append((time.perf_counter() - t0) * 1000.0)

        t_new: list[float] = []
        for _ in range(iters):
            t0 = time.perf_counter()
            pre.prepare_rknn(img)
            t_new.append((time.perf_counter() - t0) * 1000.0)

        old_mean = float(np.mean(t_old))
        new_mean = float(np.mean(t_new))
        speedup = round(old_mean / max(1e-6, new_mean), 2)
        results[f'{w}x{h}'] = {
            'stateless_ms': _summarize(t_old),
            'preallocated_ms': _summarize(t_new),
            'speedup_x': speedup,
        }
    return results


def _run_engine_loop(
    engine: ScenarioCBoardEngine,
    frame: np.ndarray,
    iters: int,
    warmup: int,
    pose_interval: int,
) -> dict:
    engine.reset_pose_cache()
    engine.tracker.reset()
    for _ in range(warmup):
        engine.infer_frame(frame, use_pose_cache=True, pose_interval=pose_interval)

    stages: dict[str, list[float]] = {
        'prep_ms': [],
        'phone_ms': [],
        'phone_post_ms': [],
        'pose_ms': [],
        'pose_post_ms': [],
        'logic_ms': [],
        'total_ms': [],
    }
    pose_triggers = 0
    pose_reuses = 0
    t_start = time.perf_counter()
    for _ in range(iters):
        res = engine.infer_frame(frame, use_pose_cache=True, pose_interval=pose_interval)
        if res['pose_triggered']:
            pose_triggers += 1
        if res['pose_reused']:
            pose_reuses += 1
        tm = res['timing_ms']
        for k in stages:
            stages[k].append(float(tm[k]))
    elapsed = time.perf_counter() - t_start
    return {
        'iters': iters,
        'pose_interval': pose_interval,
        'fps': round(iters / max(1e-6, elapsed), 2),
        'pose_triggers': pose_triggers,
        'pose_reuses': pose_reuses,
        'stages_ms': {k: _summarize(v) for k, v in stages.items()},
    }


def main() -> int:
    models_dir = _HERE / 'models'
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prep-only', action='store_true', help='Only benchmark preprocessing speedup')
    parser.add_argument('--phone-model', type=Path, default=models_dir / 'phone_v1_rk3566_i8.rknn')
    parser.add_argument('--pose-model', type=Path, default=models_dir / 'yolo11n_pose_rk3566_hybrid.rknn')
    parser.add_argument('--backend', choices=['auto', 'rknn_zc', 'rknn', 'onnx'], default='auto')
    parser.add_argument('--idle-image', type=Path, default=None, help='Optional no-phone image for idle timing')
    parser.add_argument('--phone-image', type=Path, default=None, help='Optional holding-phone image for active timing')
    parser.add_argument('--iters', type=int, default=60)
    parser.add_argument('--warmup', type=int, default=5)
    parser.add_argument('--cv-threads', type=int, default=2)
    parser.add_argument('--output-json', type=Path, default=None)
    args = parser.parse_args()

    if args.cv_threads > 0:
        cv2.setNumThreads(args.cv_threads)

    report: dict = {'cv_threads': args.cv_threads, 'preprocessing': benchmark_preprocessing(iters=args.iters)}

    if not args.prep_only:
        if not args.phone_model.is_file() or not args.pose_model.is_file():
            raise FileNotFoundError(
                f'Model files not found ({args.phone_model}, {args.pose_model}). '
                'Pass --prep-only or specify --phone-model / --pose-model.'
            )
        engine = ScenarioCBoardEngine(
            phone_model_path=args.phone_model,
            pose_model_path=args.pose_model,
            backend=args.backend,
        )
        try:
            idle_frame = (
                cv2.imread(str(args.idle_image))
                if args.idle_image is not None
                else np.zeros((480, 640, 3), dtype=np.uint8)
            )
            if idle_frame is None:
                raise RuntimeError(f'Cannot read idle image: {args.idle_image}')
            report['engine_idle'] = _run_engine_loop(
                engine, idle_frame, iters=args.iters, warmup=args.warmup, pose_interval=3
            )
            if args.phone_image is not None:
                phone_frame = cv2.imread(str(args.phone_image))
                if phone_frame is None:
                    raise RuntimeError(f'Cannot read phone image: {args.phone_image}')
                report['engine_phone_interval1'] = _run_engine_loop(
                    engine, phone_frame, iters=args.iters, warmup=args.warmup, pose_interval=1
                )
                report['engine_phone_interval3'] = _run_engine_loop(
                    engine, phone_frame, iters=args.iters, warmup=args.warmup, pose_interval=3
                )
        finally:
            engine.close()

    text = json.dumps(report, ensure_ascii=False, indent=2)
    print(text, flush=True)
    if args.output_json is not None:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(text + '\n', encoding='utf-8')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
