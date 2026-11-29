#!/usr/bin/env python3
"""Convert split-head ONNX models to RK3566 RKNN and verify against val_smoke FP32 reference.

Runs inside a Linux x86_64 environment with rknn-toolkit2 installed (e.g. Grok Bot cloud PC).
Zero dependency on PyTorch or Ultralytics.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import platform
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np

try:
    from rknn_postprocess import (
        decode_phone_outputs,
        decode_pose_outputs,
        prepare_rknn_input,
    )
    from scenario_c import classify_phones_with_pose, extract_primary_person_from_arrays
except ImportError:
    _BASE = Path(__file__).resolve().parent.parent
    if str(_BASE) not in sys.path:
        sys.path.insert(0, str(_BASE))
    from core.scenario_c import classify_phones_with_pose, extract_primary_person_from_arrays
    from deploy_rknn.rknn_postprocess import (
        decode_phone_outputs,
        decode_pose_outputs,
        prepare_rknn_input,
    )

KEYPOINT_HEAD_WRIST_INDICES = (0, 1, 2, 3, 4, 9, 10)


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


def build_rknn_model(
    onnx_path: Path,
    out_rknn: Path,
    target: str,
    dtype: str,
    bundle_dir: Path,
    calib_list: Path | None,
    quant_algo: str = 'normal',
    keep_open: bool = False,
) -> tuple[dict, object | None]:
    """Convert one ONNX file to .rknn (i8 or fp16) targeting Rockchip NPU."""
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
            'std_values': [[255, 255, 255]],
            'target_platform': target,
        }
        if do_quant:
            cfg['quantized_algorithm'] = quant_algo
        _check_ret(rknn.config(**cfg), 'config')
        _check_ret(rknn.load_onnx(model=str(onnx_path)), 'load_onnx')

        if do_quant:
            with tempfile.TemporaryDirectory() as td:
                abs_dataset = _materialize_calib_file(bundle_dir, calib_list, Path(td))
                _check_ret(rknn.build(do_quantization=True, dataset=abs_dataset), 'build(i8)')
        else:
            _check_ret(rknn.build(do_quantization=False), 'build(fp16)')

        _check_ret(rknn.export_rknn(str(out_rknn)), 'export_rknn')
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


def evaluate_live_simulator(
    bundle_dir: Path,
    phone_rknn,
    pose_rknn,
    phone_name: str,
    pose_name: str,
    ref_path: Path,
) -> dict:
    """Run already-built live RKNN instances in PC simulator against Mac FP32 ONNX reference."""
    ref = json.loads(ref_path.read_text(encoding='utf-8'))
    imgsz = int(ref['imgsz'])
    conf_thr = float(ref['conf_thr'])
    pose_conf_thr = float(ref['pose_conf_thr'])
    nms_iou = float(ref['nms_iou'])

    ref_phone_total = 0
    matched_phones = 0
    matched_ious: list[float] = []
    conf_deltas: list[float] = []
    bg_total = 0
    bg_fp = 0

    ref_person_total = 0
    sim_person_matched = 0
    all_kpt_l2: list[float] = []
    head_wrist_kpt_l2: list[float] = []

    sc_total = 0
    sc_agreed = 0
    per_image: list[dict] = []

    for item in ref['items']:
        img_path = bundle_dir / item['image']
        bgr = cv2.imread(str(img_path))
        if bgr is None:
            raise RuntimeError(f'Cannot read val_smoke image {img_path}')
        inp, meta = prepare_rknn_input(bgr, imgsz=imgsz)

        ph_out = phone_rknn.inference(inputs=[inp], data_format=['nhwc'])
        sim_phones = decode_phone_outputs(ph_out, meta, conf_thr=conf_thr, nms_iou=nms_iou)

        ps_out = pose_rknn.inference(inputs=[inp], data_format=['nhwc'])
        p_boxes, p_confs, p_kxy, p_kcf = decode_pose_outputs(
            ps_out, meta, conf_thr=pose_conf_thr, nms_iou=nms_iou
        )
        sim_person = extract_primary_person_from_arrays(
            p_boxes, p_confs, p_kxy, p_kcf, min_person_conf=pose_conf_thr
        )
        sim_sc = classify_phones_with_pose(sim_phones, sim_person, conf_thr=conf_thr, require_wrist=False)
        sim_labels = sorted(d['class_name'] for d in sim_sc['detections'])

        # Phone metrics vs FP32 ONNX reference
        ref_phones = item['phones']
        ref_phone_total += len(ref_phones)
        if not ref_phones and item['role'] in ('incar_background', 'hard_negative'):
            bg_total += 1
            if sim_phones:
                bg_fp += 1

        used = set()
        for rbox in ref_phones:
            best_j = None
            best_iou = 0.0
            for j, sbox in enumerate(sim_phones):
                if j in used:
                    continue
                iou_val = _box_iou(rbox['xyxy'], sbox['xyxy'])
                if iou_val > best_iou:
                    best_iou = iou_val
                    best_j = j
            if best_j is not None and best_iou >= 0.30:
                used.add(best_j)
                matched_phones += 1
                matched_ious.append(best_iou)
                conf_deltas.append(sim_phones[best_j]['confidence'] - rbox['confidence'])

        # Pose keypoint metrics vs FP32 ONNX reference
        ref_person = item['primary_person']
        if ref_person is not None:
            ref_person_total += 1
            if sim_person is not None:
                sim_person_matched += 1
                sim_best_i = max(
                    (i for i, c in enumerate(p_confs) if c >= pose_conf_thr),
                    key=lambda i: (p_boxes[i][2] - p_boxes[i][0]) * (p_boxes[i][3] - p_boxes[i][1]),
                )
                skxy = p_kxy[sim_best_i]
                rkxy = ref_person['kpts_xy']
                rkcf = ref_person['kpts_conf']
                for k in range(17):
                    if rkcf[k] >= 0.30:
                        err = math.hypot(skxy[k][0] - rkxy[k][0], skxy[k][1] - rkxy[k][1])
                        all_kpt_l2.append(err)
                        if k in KEYPOINT_HEAD_WRIST_INDICES:
                            head_wrist_kpt_l2.append(err)

        sc_total += 1
        agreed = sim_labels == item['scenario_c_labels']
        if agreed:
            sc_agreed += 1

        per_image.append({
            'id': item['id'],
            'ref_labels': item['scenario_c_labels'],
            'sim_labels': sim_labels,
            'agreed': agreed,
            'ref_phone_n': len(ref_phones),
            'sim_phone_n': len(sim_phones),
        })

    return {
        'phone_rknn': phone_name,
        'pose_rknn': pose_name,
        'ref_phone_boxes': ref_phone_total,
        'matched_phone_boxes': matched_phones,
        'mean_matched_iou': round(float(np.mean(matched_ious)), 4) if matched_ious else None,
        'mean_conf_delta': round(float(np.mean(conf_deltas)), 4) if conf_deltas else None,
        'bg_images': bg_total,
        'bg_fp': bg_fp,
        'ref_persons': ref_person_total,
        'matched_persons': sim_person_matched,
        'mean_all_kpt_l2_px': round(float(np.mean(all_kpt_l2)), 2) if all_kpt_l2 else None,
        'mean_head_wrist_l2_px': round(float(np.mean(head_wrist_kpt_l2)), 2) if head_wrist_kpt_l2 else None,
        'scenario_c_agreed': sc_agreed,
        'scenario_c_total': sc_total,
        'per_image': per_image,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bundle-dir', type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument('--output-dir', type=Path, default=None)
    parser.add_argument('--target', default='rk3566')
    parser.add_argument('--phone-dtype', choices=['i8', 'fp16'], default='i8')
    parser.add_argument('--pose-dtype', choices=['i8', 'fp16'], default='i8')
    parser.add_argument('--also-pose-fp16', action='store_true', help='Also build FP16 pose fallback when pose-dtype=i8')
    parser.add_argument('--quant-algo', choices=['normal', 'mmse', 'kl_divergence'], default='normal')
    parser.add_argument('--skip-sim', action='store_true')
    args = parser.parse_args()

    arch = platform.machine()
    if arch != 'x86_64':
        raise SystemExit(f'[FAIL] rknn-toolkit2 conversion requires Linux x86_64, got {arch}.')
    _import_rknn()

    bundle_dir = args.bundle_dir.resolve()
    out_dir = (args.output_dir or (bundle_dir / 'rknn_output')).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    phone_onnx = bundle_dir / 'models' / 'phone_v1_rknn.onnx'
    pose_onnx = bundle_dir / 'models' / 'yolo11n_pose_rknn.onnx'
    phone_rknn_path = out_dir / f'phone_v1_{args.target}_{args.phone_dtype}.rknn'
    pose_rknn_path = out_dir / f'yolo11n_pose_{args.target}_{args.pose_dtype}.rknn'
    pose_fp16_path = out_dir / f'yolo11n_pose_{args.target}_fp16.rknn'

    keep_live = not args.skip_sim
    sim_reports: list[dict] = []
    phone_live = pose_live = pose_fp16_live = None
    pose_fp16_info = None

    try:
        print(f'[1/3] Building {phone_rknn_path.name}...', flush=True)
        phone_info, phone_live = build_rknn_model(
            phone_onnx, phone_rknn_path, target=args.target, dtype=args.phone_dtype,
            bundle_dir=bundle_dir, calib_list=bundle_dir / 'calib_phone.txt',
            quant_algo=args.quant_algo, keep_open=keep_live,
        )
        print(f'      Done ({phone_info["size_mb"]} MB, sha256={phone_info["sha256"][:12]}...)', flush=True)

        print(f'[2/3] Building {pose_rknn_path.name}...', flush=True)
        pose_info, pose_live = build_rknn_model(
            pose_onnx, pose_rknn_path, target=args.target, dtype=args.pose_dtype,
            bundle_dir=bundle_dir, calib_list=bundle_dir / 'calib_pose.txt',
            quant_algo=args.quant_algo, keep_open=keep_live,
        )
        print(f'      Done ({pose_info["size_mb"]} MB, sha256={pose_info["sha256"][:12]}...)', flush=True)

        if args.also_pose_fp16 and args.pose_dtype == 'i8':
            print(f'[2b]  Building fallback {pose_fp16_path.name}...', flush=True)
            pose_fp16_info, pose_fp16_live = build_rknn_model(
                pose_onnx, pose_fp16_path, target=args.target, dtype='fp16',
                bundle_dir=bundle_dir, calib_list=None, keep_open=keep_live,
            )
            print(f'      Done ({pose_fp16_info["size_mb"]} MB, sha256={pose_fp16_info["sha256"][:12]}...)', flush=True)

        if not args.skip_sim:
            ref_path = bundle_dir / 'val_smoke_ref.json'
            print(f'[3/3] Running RKNN PC simulator verification against {ref_path.name}...', flush=True)
            _check_ret(phone_live.init_runtime(), 'init phone sim runtime')
            _check_ret(pose_live.init_runtime(), 'init pose sim runtime')
            sim_main = evaluate_live_simulator(
                bundle_dir, phone_live, pose_live, phone_rknn_path.name, pose_rknn_path.name, ref_path
            )
            sim_reports.append(sim_main)
            print(
                f"      [{args.phone_dtype}+{args.pose_dtype}] "
                f"phone={sim_main['matched_phone_boxes']}/{sim_main['ref_phone_boxes']} "
                f"(IoU={sim_main['mean_matched_iou']}), bg_FP={sim_main['bg_fp']}/{sim_main['bg_images']}, "
                f"person={sim_main['matched_persons']}/{sim_main['ref_persons']}, "
                f"head_wrist_L2={sim_main['mean_head_wrist_l2_px']}px, "
                f"Scenario C={sim_main['scenario_c_agreed']}/{sim_main['scenario_c_total']}",
                flush=True,
            )
            if (
                args.pose_dtype == 'i8'
                and sim_main['mean_head_wrist_l2_px'] is not None
                and sim_main['mean_head_wrist_l2_px'] > 8.0
            ):
                print(
                    f"[WARN] INT8 pose head/wrist L2 error is {sim_main['mean_head_wrist_l2_px']} px (> 8.0 px). "
                    'Recommend deploying yolo11n_pose_rk3566_fp16.rknn or hybrid pose on TaishanPi!',
                    flush=True,
                )

            if pose_fp16_live is not None:
                _check_ret(pose_fp16_live.init_runtime(), 'init pose fp16 sim runtime')
                sim_fp16 = evaluate_live_simulator(
                    bundle_dir, phone_live, pose_fp16_live, phone_rknn_path.name, pose_fp16_path.name, ref_path
                )
                sim_reports.append(sim_fp16)
                print(
                    f"      [{args.phone_dtype}+fp16] "
                    f"person={sim_fp16['matched_persons']}/{sim_fp16['ref_persons']}, "
                    f"head_wrist_L2={sim_fp16['mean_head_wrist_l2_px']}px, "
                    f"Scenario C={sim_fp16['scenario_c_agreed']}/{sim_fp16['scenario_c_total']}",
                    flush=True,
                )
    finally:
        for obj in (pose_fp16_live, pose_live, phone_live):
            if obj is not None:
                obj.release()

    report = {
        'target': args.target,
        'artifacts': [x for x in (phone_info, pose_info, pose_fp16_info) if x is not None],
        'simulator_verification': sim_reports,
    }
    report_path = out_dir / 'conversion_report.json'
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(f'Conversion report saved: {report_path}', flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
