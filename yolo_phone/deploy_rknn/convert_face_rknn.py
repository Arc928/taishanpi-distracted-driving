#!/usr/bin/env python3
"""Convert RetinaFace_mobile320 and 2d106det ONNX models to RK3566 RKNN and verify in simulator.

Runs inside a Linux x86_64 environment with rknn-toolkit2 installed (e.g. Grok Bot cloud PC).
Zero dependency on PyTorch or Ultralytics.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np

try:
    from face_metrics import extract_face_metrics  # type: ignore[import-not-found]
    from face_postprocess import (  # type: ignore[import-not-found]
        decode_landmark106_outputs,
        decode_retinaface_outputs,
        pick_primary_face,
        prepare_landmark_crop,
        prepare_landmark_rknn,
        prepare_retinaface_rknn,
    )
except ImportError:
    _BASE = Path(__file__).resolve().parent.parent
    if str(_BASE) not in sys.path:
        sys.path.insert(0, str(_BASE))
    from core.face_metrics import extract_face_metrics
    from deploy_rknn.face_postprocess import (
        decode_landmark106_outputs,
        decode_retinaface_outputs,
        pick_primary_face,
        prepare_landmark_crop,
        prepare_landmark_rknn,
        prepare_retinaface_rknn,
    )


def _import_rknn():
    try:
        from rknn.api import RKNN  # type: ignore[import-not-found]
        return RKNN
    except ImportError as exc:  # pragma: no cover - only runs on Linux x86_64
        raise SystemExit(
            'Cannot import rknn.api.RKNN. Run ./setup_grok_env.sh first inside Linux x86_64.'
        ) from exc


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def _check_ret(ret: int | None, step: str) -> None:
    if ret not in (0, None):
        raise RuntimeError(f'RKNN {step} failed with return code {ret}')


def _box_iou(a: list[float], b: list[float]) -> float:
    x1 = max(a[0], b[0])
    y1 = max(a[1], b[1])
    x2 = min(a[2], b[2])
    y2 = min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    return inter / (area_a + area_b - inter + 1e-7)


def _materialize_calib_file(bundle_dir: Path, list_path: Path, tmp_dir: Path) -> str:
    lines = [ln.strip() for ln in list_path.read_text(encoding='utf-8').splitlines() if ln.strip()]
    if not lines:
        raise ValueError(f'Calibration list is empty: {list_path}')
    abs_lines: list[str] = []
    for rel in lines:
        p = (bundle_dir / rel).resolve()
        if not p.is_file():
            raise FileNotFoundError(f'Missing calibration image: {p}')
        abs_lines.append(str(p))
    tmp_txt = tmp_dir / f'abs_{list_path.name}'
    tmp_txt.write_text('\n'.join(abs_lines) + '\n', encoding='utf-8')
    return str(tmp_txt)


def build_retinaface_rknn(
    onnx_path: Path,
    out_rknn: Path,
    target: str,
    dtype: str,
    bundle_dir: Path,
    calib_list: Path | None,
    quant_algo: str = 'normal',
    keep_open: bool = False,
) -> tuple[dict, object | None]:
    """Convert RetinaFace_mobile320.onnx (BGR - [104, 117, 123]) to RKNN."""
    if not onnx_path.is_file():
        raise FileNotFoundError(f'Missing ONNX file: {onnx_path}')
    do_quant = dtype == 'i8'
    if do_quant and calib_list is None:
        raise ValueError(f'INT8 conversion requires calibration list for {onnx_path.name}')

    RKNN = _import_rknn()
    out_rknn.parent.mkdir(parents=True, exist_ok=True)
    rknn = RKNN(verbose=False)
    success = False
    try:
        cfg = {
            'mean_values': [[104, 117, 123]],
            'std_values': [[1, 1, 1]],
            'target_platform': target,
        }
        if do_quant:
            cfg['quantized_algorithm'] = quant_algo
            # Dataset JPEGs are decoded as RGB by toolkit; swap to BGR to match runtime BGR input.
            cfg['quant_img_RGB2BGR'] = True
        _check_ret(rknn.config(**cfg), 'config(retinaface)')
        _check_ret(rknn.load_onnx(model=str(onnx_path)), 'load_onnx(retinaface)')
        if do_quant:
            with tempfile.TemporaryDirectory() as td:
                abs_dataset = _materialize_calib_file(bundle_dir, calib_list, Path(td))
                _check_ret(rknn.build(do_quantization=True, dataset=abs_dataset), 'build(retinaface i8)')
        else:
            _check_ret(rknn.build(do_quantization=False), 'build(retinaface fp16)')
        _check_ret(rknn.export_rknn(str(out_rknn)), 'export_rknn(retinaface)')
        success = True
    finally:
        if not keep_open or not success:
            rknn.release()

    info = {
        'path': str(out_rknn),
        'filename': out_rknn.name,
        'dtype': dtype,
        'quant_algo': quant_algo if do_quant else None,
        'size_mb': round(out_rknn.stat().st_size / (1024 * 1024), 3),
        'sha256': _sha256(out_rknn),
    }
    return info, (rknn if keep_open else None)


def build_landmark_rknn(
    onnx_path: Path,
    out_rknn: Path,
    target: str,
    dtype: str,
    bundle_dir: Path,
    calib_list: Path | None,
    quant_algo: str = 'normal',
    keep_open: bool = False,
) -> tuple[dict, object | None]:
    """Convert 2d106det_static.onnx (embedded Sub 127.5 / Mul 0.0078125, RGB input) to RKNN."""
    if not onnx_path.is_file():
        raise FileNotFoundError(f'Missing ONNX file: {onnx_path}')
    do_quant = dtype == 'i8'
    if do_quant and calib_list is None:
        raise ValueError(f'INT8 conversion requires calibration list for {onnx_path.name}')

    RKNN = _import_rknn()
    out_rknn.parent.mkdir(parents=True, exist_ok=True)
    rknn = RKNN(verbose=False)
    success = False
    try:
        cfg = {
            'mean_values': [[0, 0, 0]],
            'std_values': [[1, 1, 1]],
            'target_platform': target,
        }
        if do_quant:
            cfg['quantized_algorithm'] = quant_algo
        _check_ret(rknn.config(**cfg), 'config(2d106det)')
        _check_ret(
            rknn.load_onnx(
                model=str(onnx_path),
                inputs=['data'],
                input_size_list=[[1, 3, 192, 192]],
            ),
            'load_onnx(2d106det)',
        )
        if do_quant:
            with tempfile.TemporaryDirectory() as td:
                abs_dataset = _materialize_calib_file(bundle_dir, calib_list, Path(td))
                _check_ret(rknn.build(do_quantization=True, dataset=abs_dataset), 'build(2d106det i8)')
        else:
            _check_ret(rknn.build(do_quantization=False), 'build(2d106det fp16)')
        _check_ret(rknn.export_rknn(str(out_rknn)), 'export_rknn(2d106det)')
        success = True
    finally:
        if not keep_open or not success:
            rknn.release()

    info = {
        'path': str(out_rknn),
        'filename': out_rknn.name,
        'dtype': dtype,
        'quant_algo': quant_algo if do_quant else None,
        'size_mb': round(out_rknn.stat().st_size / (1024 * 1024), 3),
        'sha256': _sha256(out_rknn),
    }
    return info, (rknn if keep_open else None)


def evaluate_face_simulator(
    bundle_dir: Path,
    rf_rknn,
    lmk_rknn,
    rf_name: str,
    lmk_name: str,
    ref_path: Path,
) -> dict:
    """Evaluate converted RetinaFace + 2d106det RKNN models in PC simulator against FP32 ONNX reference."""
    ref = json.loads(ref_path.read_text(encoding='utf-8'))
    face_conf = float(ref['face_conf'])
    face_iou = float(ref['face_nms_iou'])

    ref_faces = 0
    matched_faces = 0
    face_ious: list[float] = []
    ref_box_l2_errs: list[float] = []
    e2e_l2_errs: list[float] = []
    ear_errs: list[float] = []
    mar_errs: list[float] = []
    yaw_errs: list[float] = []
    pitch_errs: list[float] = []

    for item in ref['items']:
        img_path = bundle_dir / item['image']
        bgr = cv2.imread(str(img_path))
        if bgr is None:
            raise RuntimeError(f'Cannot read smoke image {img_path}')
        h, w = bgr.shape[:2]

        rf_tensor, rf_meta = prepare_retinaface_rknn(bgr)
        rf_outs = rf_rknn.inference(inputs=[rf_tensor], data_format=['nhwc'])
        faces = decode_retinaface_outputs(rf_outs, rf_meta, conf_thr=face_conf, nms_iou=face_iou)
        sim_face = pick_primary_face(faces)

        ref_box = item.get('face_box')
        ref_lmk = item.get('lmk106')
        if ref_box is None or ref_lmk is None:
            continue
        ref_faces += 1
        ref_lmk_arr = np.asarray(ref_lmk, dtype=np.float32)

        # 1) Landmark precision given identical reference face box
        crop_ref, _, im_ref = prepare_landmark_crop(bgr, ref_box)
        lmk_outs_ref = lmk_rknn.inference(inputs=[prepare_landmark_rknn(crop_ref)], data_format=['nhwc'])
        sim_lmk_ref = decode_landmark106_outputs(lmk_outs_ref, im_ref)
        ref_box_l2_errs.extend(np.linalg.norm(sim_lmk_ref - ref_lmk_arr, axis=1).tolist())

        if sim_face is None:
            continue
        iou_val = _box_iou(sim_face['xyxy'], ref_box)
        if iou_val >= 0.5:
            matched_faces += 1
        face_ious.append(iou_val)

        # 2) End-to-end landmarks + EAR/MAR/Yaw/Pitch with simulator face box
        crop_sim, _, im_sim = prepare_landmark_crop(bgr, sim_face['xyxy'])
        lmk_outs_sim = lmk_rknn.inference(inputs=[prepare_landmark_rknn(crop_sim)], data_format=['nhwc'])
        sim_lmk_e2e = decode_landmark106_outputs(lmk_outs_sim, im_sim)
        e2e_l2_errs.extend(np.linalg.norm(sim_lmk_e2e - ref_lmk_arr, axis=1).tolist())

        sim_metrics = extract_face_metrics(sim_face['xyxy'], sim_lmk_e2e, w, h, conf=sim_face['confidence'])
        ear_errs.append(abs(sim_metrics['ear'] - float(item['ear'])))
        mar_errs.append(abs(sim_metrics['mar'] - float(item['mar'])))
        yaw_errs.append(abs(sim_metrics['yaw_deg'] - float(item['yaw_deg'])))
        pitch_errs.append(abs(sim_metrics['pitch_deg'] - float(item['pitch_deg'])))

    return {
        'retinaface_rknn': rf_name,
        'landmark_rknn': lmk_name,
        'ref_faces': ref_faces,
        'matched_faces': matched_faces,
        'mean_face_iou': round(float(np.mean(face_ious)), 4) if face_ious else None,
        'ref_box_median_l2_px': round(float(np.median(ref_box_l2_errs)), 3) if ref_box_l2_errs else None,
        'ref_box_max_l2_px': round(float(np.max(ref_box_l2_errs)), 3) if ref_box_l2_errs else None,
        'e2e_median_l2_px': round(float(np.median(e2e_l2_errs)), 3) if e2e_l2_errs else None,
        'ear_mae': round(float(np.mean(ear_errs)), 4) if ear_errs else None,
        'mar_mae': round(float(np.mean(mar_errs)), 4) if mar_errs else None,
        'yaw_mae_deg': round(float(np.mean(yaw_errs)), 2) if yaw_errs else None,
        'pitch_mae_deg': round(float(np.mean(pitch_errs)), 2) if pitch_errs else None,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bundle-dir', type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument('--output-dir', type=Path, default=None)
    parser.add_argument('--target', default='rk3566')
    parser.add_argument('--quant-algo', choices=['normal', 'mmse', 'kl_divergence'], default='normal')
    parser.add_argument('--skip-sim', action='store_true')
    args = parser.parse_args()

    arch = platform.machine()
    if arch != 'x86_64':
        raise SystemExit(f'[FAIL] rknn-toolkit2 conversion requires Linux x86_64, got {arch}.')
    _import_rknn()

    bundle_dir = args.bundle_dir.resolve()
    out_dir = (args.output_dir or (bundle_dir / 'rknn_face_output')).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    rf_onnx = bundle_dir / 'models' / 'RetinaFace_mobile320.onnx'
    lmk_onnx = bundle_dir / 'models' / '2d106det_static.onnx'

    rf_i8_path = out_dir / f'retinaface_mobile320_{args.target}_i8.rknn'
    rf_fp16_path = out_dir / f'retinaface_mobile320_{args.target}_fp16.rknn'
    lmk_fp16_path = out_dir / f'landmark_2d106_{args.target}_fp16.rknn'
    lmk_i8_path = out_dir / f'landmark_2d106_{args.target}_i8.rknn'

    keep_live = not args.skip_sim
    rf_i8_live = rf_fp16_live = lmk_fp16_live = lmk_i8_live = None
    sim_reports: list[dict] = []
    artifacts: list[dict] = []

    try:
        print(f'[1/4] Building {rf_i8_path.name}...', flush=True)
        info, rf_i8_live = build_retinaface_rknn(
            rf_onnx, rf_i8_path, args.target, 'i8',
            bundle_dir, bundle_dir / 'calib_retinaface.txt', args.quant_algo, keep_open=keep_live,
        )
        artifacts.append(info)
        print(f'      Done ({info["size_mb"]} MB, sha256={info["sha256"][:12]}...)', flush=True)

        print(f'[2/4] Building {rf_fp16_path.name}...', flush=True)
        info, rf_fp16_live = build_retinaface_rknn(
            rf_onnx, rf_fp16_path, args.target, 'fp16',
            bundle_dir, None, keep_open=keep_live,
        )
        artifacts.append(info)
        print(f'      Done ({info["size_mb"]} MB, sha256={info["sha256"][:12]}...)', flush=True)

        print(f'[3/4] Building {lmk_fp16_path.name} (recommended default)...', flush=True)
        info, lmk_fp16_live = build_landmark_rknn(
            lmk_onnx, lmk_fp16_path, args.target, 'fp16',
            bundle_dir, None, keep_open=keep_live,
        )
        artifacts.append(info)
        print(f'      Done ({info["size_mb"]} MB, sha256={info["sha256"][:12]}...)', flush=True)

        print(f'[4/4] Building {lmk_i8_path.name}...', flush=True)
        info, lmk_i8_live = build_landmark_rknn(
            lmk_onnx, lmk_i8_path, args.target, 'i8',
            bundle_dir, bundle_dir / 'calib_landmark.txt', args.quant_algo, keep_open=keep_live,
        )
        artifacts.append(info)
        print(f'      Done ({info["size_mb"]} MB, sha256={info["sha256"][:12]}...)', flush=True)

        if not args.skip_sim:
            ref_path = bundle_dir / 'val_smoke_face_ref.json'
            print(f'[SIM] Initializing PC simulators against {ref_path.name}...', flush=True)
            for name, obj in (
                (rf_i8_path.name, rf_i8_live),
                (rf_fp16_path.name, rf_fp16_live),
                (lmk_fp16_path.name, lmk_fp16_live),
                (lmk_i8_path.name, lmk_i8_live),
            ):
                _check_ret(obj.init_runtime(), f'init sim runtime ({name})')

            for rf_obj, rf_n, lmk_obj, lmk_n in (
                (rf_i8_live, rf_i8_path.name, lmk_fp16_live, lmk_fp16_path.name),
                (rf_i8_live, rf_i8_path.name, lmk_i8_live, lmk_i8_path.name),
                (rf_fp16_live, rf_fp16_path.name, lmk_fp16_live, lmk_fp16_path.name),
            ):
                rep = evaluate_face_simulator(bundle_dir, rf_obj, lmk_obj, rf_n, lmk_n, ref_path)
                sim_reports.append(rep)
                print(
                    f"      [{rf_n} + {lmk_n}] faces={rep['matched_faces']}/{rep['ref_faces']} "
                    f"(IoU={rep['mean_face_iou']}), ref_box_L2={rep['ref_box_median_l2_px']}px "
                    f"(max={rep['ref_box_max_l2_px']}px), EAR_MAE={rep['ear_mae']}, "
                    f"MAR_MAE={rep['mar_mae']}, Yaw_MAE={rep['yaw_mae_deg']}°, Pitch_MAE={rep['pitch_mae_deg']}°",
                    flush=True,
                )
    finally:
        for obj in (lmk_i8_live, lmk_fp16_live, rf_fp16_live, rf_i8_live):
            if obj is not None:
                obj.release()

    report = {
        'target': args.target,
        'recommended': {
            'face_det': rf_i8_path.name,
            'face_lmk': lmk_fp16_path.name,
        },
        'artifacts': artifacts,
        'simulator_verification': sim_reports,
    }
    report_path = out_dir / 'conversion_report.json'
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(f'Conversion report saved: {report_path}', flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
