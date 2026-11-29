#!/usr/bin/env python3
"""Hybrid-quantize yolo11n_pose_rknn.onnx (INT8 backbone + FP16 keypoint head) for RK3566.

Builds and compares up to 3 hybrid quantization candidates in one run using rknn-toolkit2:
  - kpt_out:       INT8 everywhere except final cv4.*.2 / kpt_0..2 keypoint output layers (FP16)
  - cv4_head:      INT8 backbone/neck/box/cls + entire cv4 keypoint head branch (FP16)
  - auto_plus_kpt: rknn-toolkit2 auto-proposal layers + kpt_out (FP16)

Evaluates each candidate immediately in the PC simulator (init_runtime right after
hybrid_quantization_step2, before release) against val_smoke_ref.json.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import shutil
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np

try:
    from rknn_postprocess import decode_pose_outputs, prepare_rknn_input
    from scenario_c import classify_phones_with_pose, extract_primary_person_from_arrays
except ImportError:
    _BASE = Path(__file__).resolve().parent.parent
    if str(_BASE) not in sys.path:
        sys.path.insert(0, str(_BASE))
    from core.scenario_c import classify_phones_with_pose, extract_primary_person_from_arrays
    from deploy_rknn.rknn_postprocess import decode_pose_outputs, prepare_rknn_input

KEYPOINT_HEAD_WRIST_INDICES = (0, 1, 2, 3, 4, 9, 10)
DEFAULT_MODES = ('kpt_out', 'cv4_head', 'auto_plus_kpt')


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def _check_ret(ret: int | None, step: str) -> None:
    if ret not in (0, None):
        raise RuntimeError(f'RKNN {step} failed with return code {ret}')


def load_cfg_yaml(path: Path) -> tuple[dict, bool]:
    """Load an rknn-toolkit2 quantization.cfg file, handling %YAML 1.2 directives cleanly."""
    raw = path.read_text(encoding='utf-8')
    lines = raw.splitlines()
    had_yaml12 = bool(lines and lines[0].strip() == '%YAML 1.2')
    try:
        from ruamel.yaml import YAML  # type: ignore[import-not-found]

        yml = YAML(typ='safe')
        data = yml.load(raw)
    except ImportError:
        import yaml

        idx = 0
        if lines and lines[0].strip().startswith('%YAML'):
            idx = 1
            if idx < len(lines) and lines[idx].strip() == '---':
                idx = 2
        data = yaml.safe_load('\n'.join(lines[idx:]))
    return (dict(data) if data else {}), had_yaml12


def save_cfg_yaml(path: Path, data: dict, had_yaml12_header: bool = False) -> None:
    """Write a quantization.cfg dictionary back to YAML, preserving %YAML 1.2 when present."""
    try:
        from ruamel.yaml import YAML  # type: ignore[import-not-found]

        yml = YAML()
        yml.default_flow_style = False
        if had_yaml12_header:
            yml.version = (1, 2)
        with path.open('w', encoding='utf-8') as f:
            yml.dump(data, f)
    except ImportError:
        import yaml

        dumped = yaml.safe_dump(data, sort_keys=False, allow_unicode=True)
        if had_yaml12_header:
            dumped = '%YAML 1.2\n---\n' + dumped
        path.write_text(dumped, encoding='utf-8')


def select_hybrid_layers(quantize_params: dict, mode: str) -> list[str]:
    """Select quantize_parameters keys to promote to float16 for a given hybrid mode."""
    if mode not in DEFAULT_MODES:
        raise ValueError(f'Unsupported hybrid mode: {mode}. Expected one of {DEFAULT_MODES}')

    selected: list[str] = []
    for raw_key in quantize_params.keys():
        key = str(raw_key)
        if key.endswith(':weight') or key.endswith(':bias'):
            continue
        norm = key.lstrip('@')
        base = norm.split(':', 1)[0]
        is_kpt_out_name = base in ('kpt_0', 'kpt_1', 'kpt_2') or any(
            base.endswith(f'/{t}') for t in ('kpt_0', 'kpt_1', 'kpt_2')
        )
        is_cv4_final = any(tag in base for tag in ('cv4.0.2', 'cv4.1.2', 'cv4.2.2'))
        is_cv4_any = ('cv4.' in base) or ('/cv4' in base)

        if mode in ('kpt_out', 'auto_plus_kpt'):
            if is_kpt_out_name or is_cv4_final:
                selected.append(key)
        elif mode == 'cv4_head':
            if is_kpt_out_name or is_cv4_any:
                selected.append(key)

    return sorted(set(selected))


def patch_quantization_cfg(
    src_cfg: Path,
    dst_cfg: Path,
    fp16_layers: list[str],
    keep_existing: bool = False,
) -> list[str]:
    """Update custom_quantize_layers in quantization.cfg to run selected layers in float16."""
    data, had_yaml12 = load_cfg_yaml(src_cfg)
    existing = data.get('custom_quantize_layers') if keep_existing else None
    custom_layers: dict[str, str] = dict(existing) if isinstance(existing, dict) else {}
    for layer_name in fp16_layers:
        custom_layers[str(layer_name)] = 'float16'
    data['custom_quantize_layers'] = custom_layers
    save_cfg_yaml(dst_cfg, data, had_yaml12_header=had_yaml12)
    return sorted(custom_layers.keys())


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


def _evaluate_pose_simulator(bundle_dir: Path, pose_rknn, ref: dict) -> dict:
    """Evaluate a live Step-2 RKNN instance in PC simulator against val_smoke_ref.json."""
    imgsz = int(ref['imgsz'])
    conf_thr = float(ref['conf_thr'])
    pose_conf_thr = float(ref['pose_conf_thr'])
    nms_iou = float(ref['nms_iou'])

    ref_persons = 0
    matched_persons = 0
    all_l2: list[float] = []
    head_wrist_l2: list[float] = []
    sc_agreed = 0
    per_image: list[dict] = []

    for item in ref['items']:
        bgr = cv2.imread(str(bundle_dir / item['image']))
        if bgr is None:
            raise RuntimeError(f'Cannot read val_smoke image: {item["image"]}')
        inp, meta = prepare_rknn_input(bgr, imgsz=imgsz)
        ps_out = pose_rknn.inference(inputs=[inp], data_format=['nhwc'])
        p_boxes, p_confs, p_kxy, p_kcf = decode_pose_outputs(
            ps_out, meta, conf_thr=pose_conf_thr, nms_iou=nms_iou
        )
        sim_person = extract_primary_person_from_arrays(
            p_boxes, p_confs, p_kxy, p_kcf, min_person_conf=pose_conf_thr
        )

        ref_person = item['primary_person']
        if ref_person is not None:
            ref_persons += 1
            if sim_person is not None:
                matched_persons += 1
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
                        all_l2.append(err)
                        if k in KEYPOINT_HEAD_WRIST_INDICES:
                            head_wrist_l2.append(err)

        # Evaluate pose impact cleanly using reference phone boxes from FP32 ONNX
        sc = classify_phones_with_pose(item['phones'], sim_person, conf_thr=conf_thr, require_wrist=False)
        sim_labels = sorted(d['class_name'] for d in sc['detections'])
        agreed = sim_labels == item['scenario_c_labels']
        if agreed:
            sc_agreed += 1
        per_image.append({
            'id': item['id'],
            'ref_labels': item['scenario_c_labels'],
            'sim_labels': sim_labels,
            'agreed': agreed,
        })

    return {
        'ref_persons': ref_persons,
        'matched_persons': matched_persons,
        'mean_all_kpt_l2_px': round(float(np.mean(all_l2)), 2) if all_l2 else None,
        'mean_head_wrist_l2_px': round(float(np.mean(head_wrist_l2)), 2) if head_wrist_l2 else None,
        'max_head_wrist_l2_px': round(float(np.max(head_wrist_l2)), 2) if head_wrist_l2 else None,
        'scenario_c_agreed': sc_agreed,
        'scenario_c_total': len(ref['items']),
        'per_image': per_image,
    }


def _find_single(work_dir: Path, suffix: str) -> Path:
    matches = sorted(work_dir.glob(f'*{suffix}'))
    if len(matches) != 1:
        raise RuntimeError(f'Expected 1 *{suffix} in {work_dir}, found {[m.name for m in matches]}')
    return matches[0]


def build_hybrid_candidate(
    pose_onnx: Path,
    calib_list: Path,
    bundle_dir: Path,
    out_dir: Path,
    target: str,
    mode: str,
    quant_algo: str = 'normal',
    proposal_size: int = 5,
    ref: dict | None = None,
) -> dict:
    """Build one hybrid-quantized pose RKNN model and optionally evaluate in PC simulator."""
    from rknn.api import RKNN  # type: ignore[import-not-found]

    out_rknn = out_dir / f'yolo11n_pose_{target}_hybrid_{mode}.rknn'
    saved_cfg = out_dir / f'pose_{mode}.quantization.cfg'

    orig_cwd = Path.cwd()
    with tempfile.TemporaryDirectory() as td:
        work_dir = Path(td)
        abs_dataset = _materialize_calib_file(bundle_dir, calib_list, work_dir)
        os.chdir(work_dir)
        try:
            rknn1 = RKNN(verbose=False)
            try:
                _check_ret(
                    rknn1.config(
                        mean_values=[[0, 0, 0]],
                        std_values=[[255, 255, 255]],
                        target_platform=target,
                        quantized_algorithm=quant_algo,
                    ),
                    f'config({mode})',
                )
                _check_ret(rknn1.load_onnx(model=str(pose_onnx)), f'load_onnx({mode})')
                step1_kwargs: dict = {'dataset': abs_dataset, 'rknn_batch_size': 1}
                if mode == 'auto_plus_kpt':
                    step1_kwargs['proposal'] = True
                    step1_kwargs['proposal_dataset_size'] = proposal_size
                _check_ret(rknn1.hybrid_quantization_step1(**step1_kwargs), f'step1({mode})')
            finally:
                rknn1.release()

            model_file = _find_single(work_dir, '.model')
            data_file = _find_single(work_dir, '.data')
            cfg_file = _find_single(work_dir, '.quantization.cfg')

            cfg_data, _ = load_cfg_yaml(cfg_file)
            quant_params = cfg_data.get('quantize_parameters') or {}
            selected = select_hybrid_layers(quant_params, mode)
            if not selected and mode != 'auto_plus_kpt':
                raise RuntimeError(
                    f'No matching cv4/kpt layers found in {cfg_file.name}; sample keys={list(quant_params)[:10]}'
                )

            patched_cfg = work_dir / f'patched_{mode}.quantization.cfg'
            final_fp16_layers = patch_quantization_cfg(
                cfg_file,
                patched_cfg,
                selected,
                keep_existing=(mode == 'auto_plus_kpt'),
            )
            shutil.copyfile(patched_cfg, saved_cfg)

            rknn2 = RKNN(verbose=False)
            try:
                _check_ret(
                    rknn2.hybrid_quantization_step2(
                        model_input=str(model_file),
                        data_input=str(data_file),
                        model_quantization_cfg=str(patched_cfg),
                    ),
                    f'step2({mode})',
                )
                _check_ret(rknn2.export_rknn(str(out_rknn)), f'export_rknn({mode})')

                sim_result = None
                if ref is not None:
                    _check_ret(rknn2.init_runtime(), f'init_runtime({mode})')
                    sim_result = _evaluate_pose_simulator(bundle_dir, rknn2, ref)
            finally:
                rknn2.release()
        finally:
            os.chdir(orig_cwd)

    return {
        'mode': mode,
        'filename': out_rknn.name,
        'path': str(out_rknn),
        'cfg_path': str(saved_cfg),
        'size_mb': round(out_rknn.stat().st_size / (1024 * 1024), 3),
        'sha256': _sha256(out_rknn),
        'fp16_layer_count': len(final_fp16_layers),
        'fp16_layers': final_fp16_layers,
        'simulator': sim_result,
    }


def choose_best_candidate(results: list[dict]) -> dict | None:
    """Recommend the smallest-FP16 candidate meeting accuracy criteria, else lowest head/wrist L2."""
    evaluated = [r for r in results if r.get('simulator') is not None]
    if not evaluated:
        return None
    passing = [
        r for r in evaluated
        if r['simulator']['mean_head_wrist_l2_px'] is not None
        and r['simulator']['mean_head_wrist_l2_px'] <= 3.0
        and r['simulator']['scenario_c_agreed'] == r['simulator']['scenario_c_total']
    ]
    if passing:
        return min(
            passing,
            key=lambda r: (r['fp16_layer_count'], r['simulator']['mean_head_wrist_l2_px']),
        )
    return min(
        evaluated,
        key=lambda r: (
            -(r['simulator']['scenario_c_agreed']),
            r['simulator']['mean_head_wrist_l2_px'] if r['simulator']['mean_head_wrist_l2_px'] is not None else 1e9,
            r['fp16_layer_count'],
        ),
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bundle-dir', type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument('--output-dir', type=Path, default=None)
    parser.add_argument('--target', default='rk3566')
    parser.add_argument('--quant-algo', choices=['normal', 'mmse', 'kl_divergence'], default='normal')
    parser.add_argument('--modes', nargs='+', choices=list(DEFAULT_MODES), default=list(DEFAULT_MODES))
    parser.add_argument('--proposal-size', type=int, default=5)
    parser.add_argument('--skip-sim', action='store_true')
    args = parser.parse_args()

    arch = platform.machine()
    if arch != 'x86_64':
        raise SystemExit(f'[FAIL] rknn-toolkit2 hybrid quantization requires Linux x86_64, got {arch}.')

    try:
        from rknn.api import RKNN  # noqa: F401
    except ImportError as exc:
        raise SystemExit(
            'Cannot import rknn.api.RKNN. Run ./setup_grok_env.sh first inside Linux x86_64.'
        ) from exc

    bundle_dir = args.bundle_dir.resolve()
    out_dir = (args.output_dir or (bundle_dir / 'rknn_hybrid_output')).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    pose_onnx = bundle_dir / 'models' / 'yolo11n_pose_rknn.onnx'
    calib_pose = bundle_dir / 'calib_pose.txt'
    if not pose_onnx.is_file():
        raise FileNotFoundError(f'Missing pose ONNX: {pose_onnx}')
    if not calib_pose.is_file():
        raise FileNotFoundError(f'Missing pose calibration list: {calib_pose}')

    ref = None
    if not args.skip_sim:
        ref_path = bundle_dir / 'val_smoke_ref.json'
        ref = json.loads(ref_path.read_text(encoding='utf-8'))

    results: list[dict] = []
    for idx, mode in enumerate(args.modes, 1):
        print(f'[{idx}/{len(args.modes)}] Building hybrid pose ({mode})...', flush=True)
        res = build_hybrid_candidate(
            pose_onnx=pose_onnx,
            calib_list=calib_pose,
            bundle_dir=bundle_dir,
            out_dir=out_dir,
            target=args.target,
            mode=mode,
            quant_algo=args.quant_algo,
            proposal_size=args.proposal_size,
            ref=ref,
        )
        results.append(res)
        sim = res.get('simulator')
        sim_str = (
            f"person={sim['matched_persons']}/{sim['ref_persons']}, "
            f"head_wrist_L2={sim['mean_head_wrist_l2_px']}px (max={sim['max_head_wrist_l2_px']}px), "
            f"all_kpt_L2={sim['mean_all_kpt_l2_px']}px, "
            f"ScenarioC={sim['scenario_c_agreed']}/{sim['scenario_c_total']}"
            if sim is not None
            else 'sim skipped'
        )
        print(
            f"      {res['filename']} ({res['size_mb']} MB, fp16_layers={res['fp16_layer_count']}) | {sim_str}",
            flush=True,
        )

    rec = choose_best_candidate(results)
    if rec is not None:
        rec_copy = out_dir / f'yolo11n_pose_{args.target}_hybrid.rknn'
        shutil.copyfile(Path(rec['path']), rec_copy)
        print(
            f"\n[RECOMMENDED] {rec['filename']} -> copied to {rec_copy.name} "
            f"(fp16_layers={rec['fp16_layer_count']}, "
            f"head_wrist_L2={rec['simulator']['mean_head_wrist_l2_px']}px, "
            f"ScenarioC={rec['simulator']['scenario_c_agreed']}/{rec['simulator']['scenario_c_total']})",
            flush=True,
        )

    report = {
        'target': args.target,
        'quant_algo': args.quant_algo,
        'recommended': rec['filename'] if rec is not None else None,
        'candidates': results,
    }
    report_path = out_dir / 'hybrid_pose_report.json'
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(f'Report saved: {report_path}', flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
