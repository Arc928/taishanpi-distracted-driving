#!/usr/bin/env python3
"""Export RKNN-friendly split-head ONNX models for Scenario C and verify equivalence vs PyTorch."""
from __future__ import annotations

import argparse
import copy
import sys
import types
from pathlib import Path

import cv2
import numpy as np
import onnx
import onnxruntime as ort
import torch
from ultralytics import YOLO

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
if str(BASE) not in sys.path:
    sys.path.insert(0, str(BASE))

from core import config as current_config  # noqa: E402
from core import registry  # noqa: E402
from core.io import csv_rows, write_json  # noqa: E402
from core.scenario_c import (  # noqa: E402
    classify_phones_with_pose,
    extract_primary_person,
    extract_primary_person_from_arrays,
)
from deploy_rknn.rknn_postprocess import (  # noqa: E402
    decode_phone_outputs,
    decode_pose_outputs,
    letterbox_bgr,
    prepare_onnx_input,
)

FORBIDDEN_ONNX_OPS = frozenset({'Einsum', 'QLinearMatMul', 'MatMulInteger', 'SoftmaxCrossEntropyLoss'})


def _split_detect_forward(self, x: list[torch.Tensor]) -> tuple[torch.Tensor, ...]:
    """Return raw box regression logits and sigmoid class scores per FPN scale (no DFL/concat)."""
    outs: list[torch.Tensor] = []
    for i in range(self.nl):
        outs.append(self.cv2[i](x[i]))
        outs.append(self.cv3[i](x[i]).sigmoid())
    return tuple(outs)


def _split_pose_forward(self, x: list[torch.Tensor]) -> tuple[torch.Tensor, ...]:
    """Return raw box, sigmoid class score, and raw keypoint tensors per FPN scale."""
    outs: list[torch.Tensor] = []
    for i in range(self.nl):
        outs.append(self.cv2[i](x[i]))
        outs.append(self.cv3[i](x[i]).sigmoid())
        outs.append(self.cv4[i](x[i]))
    return tuple(outs)


def _expected_shapes(task: str, imgsz: int) -> dict[str, list[int]]:
    scales = (imgsz // 8, imgsz // 16, imgsz // 32)
    shapes: dict[str, list[int]] = {}
    for idx, hw in enumerate(scales):
        shapes[f'box_{idx}'] = [1, 64, hw, hw]
        shapes[f'cls_{idx}'] = [1, 1, hw, hw]
        if task == 'pose':
            shapes[f'kpt_{idx}'] = [1, 51, hw, hw]
    return shapes


def _validate_onnx(onnx_path: Path, task: str, imgsz: int) -> dict:
    external_data = onnx_path.with_suffix('.onnx.data')
    if external_data.exists():
        raise RuntimeError(f'ONNX exported external data file {external_data}; expected single-file ONNX.')
    model = onnx.load(str(onnx_path))
    onnx.checker.check_model(model)

    ops = {node.op_type for node in model.graph.node}
    bad_ops = sorted(ops & FORBIDDEN_ONNX_OPS)
    if bad_ops:
        raise RuntimeError(f'{onnx_path.name} contains RKNN-unsupported ops: {bad_ops}')

    inputs = {
        vi.name: [d.dim_value for d in vi.type.tensor_type.shape.dim]
        for vi in model.graph.input
    }
    if inputs != {'images': [1, 3, imgsz, imgsz]}:
        raise RuntimeError(f'{onnx_path.name} unexpected inputs {inputs}')

    outputs = {
        vo.name: [d.dim_value for d in vo.type.tensor_type.shape.dim]
        for vo in model.graph.output
    }
    expected = _expected_shapes(task, imgsz)
    if outputs != expected:
        raise RuntimeError(f'{onnx_path.name} unexpected outputs {outputs} != {expected}')

    return {
        'path': str(onnx_path),
        'size_bytes': onnx_path.stat().st_size,
        'op_count': len(model.graph.node),
        'op_types': sorted(ops),
        'outputs': outputs,
    }


def export_split_onnx(
    weights_path: Path,
    output_path: Path,
    task: str,
    imgsz: int = 640,
    opset: int = 12,
) -> dict:
    """Fuse Conv+BN, replace YOLO11 Detect/Pose head with split outputs, and export static ONNX."""
    if task not in ('detect', 'pose'):
        raise ValueError(f'Unsupported task: {task}')

    yolo = YOLO(str(weights_path))
    model = copy.deepcopy(yolo.model).cpu().eval()
    model.fuse()
    head = model.model[-1]
    if getattr(head, 'end2end', False):
        raise ValueError(f'{weights_path} uses end2end head, which is not supported by split-head export')

    if task == 'detect':
        head.forward = types.MethodType(_split_detect_forward, head)
        output_names = [name for i in range(3) for name in (f'box_{i}', f'cls_{i}')]
    else:
        head.forward = types.MethodType(_split_pose_forward, head)
        output_names = [name for i in range(3) for name in (f'box_{i}', f'cls_{i}', f'kpt_{i}')]

    output_path.parent.mkdir(parents=True, exist_ok=True)
    if output_path.exists():
        output_path.unlink()
    ext_data = output_path.with_suffix('.onnx.data')
    if ext_data.exists():
        ext_data.unlink()

    dummy = torch.zeros(1, 3, imgsz, imgsz, dtype=torch.float32)
    with torch.no_grad():
        torch.onnx.export(
            model,
            dummy,
            str(output_path),
            opset_version=opset,
            dynamo=False,
            do_constant_folding=True,
            input_names=['images'],
            output_names=output_names,
        )
    return _validate_onnx(output_path, task=task, imgsz=imgsz)


def _box_iou(a: list[float], b: list[float]) -> float:
    x1 = max(a[0], b[0])
    y1 = max(a[1], b[1])
    x2 = min(a[2], b[2])
    y2 = min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    return inter / (area_a + area_b - inter + 1e-7)


def _select_verify_val_images(
    phone_pt: YOLO,
    pose_pt: YOLO,
    conf_thr: float,
    imgsz: int,
    count: int = 5,
) -> list[tuple[str, Path]]:
    ds_root = registry.path(current_config.scenario_c()['dataset'])
    rows = [
        r for r in csv_rows(ds_root / 'manifest.csv')
        if r['split'] == 'val' and r['source'] == '3mdad' and r['role'] == 'incar_positive'
    ]
    rows.sort(key=lambda r: r['id'])
    picked: list[tuple[str, Path]] = []
    for r in rows:
        img_path = (ds_root / r['image']).resolve()
        bgr = cv2.imread(str(img_path))
        if bgr is None:
            continue
        lb_bgr, _ = letterbox_bgr(bgr, imgsz=imgsz)
        ph_res = phone_pt.predict(lb_bgr, imgsz=imgsz, conf=conf_thr, iou=0.5, classes=[0], device='cpu', verbose=False)[0]
        ps_res = pose_pt.predict(lb_bgr, imgsz=imgsz, conf=0.25, iou=0.5, device='cpu', verbose=False)[0]
        if ph_res.boxes is not None and len(ph_res.boxes) > 0 and ps_res.boxes is not None and len(ps_res.boxes) > 0:
            picked.append((r['id'], img_path))
            if len(picked) == count:
                return picked
    if len(picked) < count:
        raise RuntimeError(f'Only found {len(picked)} val positive images with phone+person detections')
    return picked


def verify_onnx_equivalence(
    phone_pt_path: Path,
    pose_pt_path: Path,
    phone_onnx_path: Path,
    pose_onnx_path: Path,
    conf_thr: float = 0.40,
    pose_conf_thr: float = 0.25,
    nms_iou: float = 0.50,
    imgsz: int = 640,
) -> dict:
    """Verify split-head ONNX + pure-NumPy decode matches PyTorch .pt on 5 pre-letterboxed val images."""
    phone_pt = YOLO(str(phone_pt_path))
    pose_pt = YOLO(str(pose_pt_path))
    phone_ort = ort.InferenceSession(str(phone_onnx_path), providers=['CPUExecutionProvider'])
    pose_ort = ort.InferenceSession(str(pose_onnx_path), providers=['CPUExecutionProvider'])

    samples = _select_verify_val_images(phone_pt, pose_pt, conf_thr=conf_thr, imgsz=imgsz, count=5)
    max_phone_box_diff = 0.0
    max_phone_conf_diff = 0.0
    max_person_box_diff = 0.0
    max_person_conf_diff = 0.0
    max_kpt_coord_diff = 0.0
    max_kpt_conf_diff = 0.0
    details: list[dict] = []

    for img_id, img_path in samples:
        bgr = cv2.imread(str(img_path))
        lb_bgr, _ = letterbox_bgr(bgr, imgsz=imgsz)
        inp, meta = prepare_onnx_input(lb_bgr, imgsz=imgsz)

        # 1. Phone detector comparison
        pt_ph_res = phone_pt.predict(
            lb_bgr, imgsz=imgsz, conf=conf_thr, iou=nms_iou, classes=[0], device='cpu', verbose=False
        )[0]
        pt_phones = [
            {'confidence': float(s), 'xyxy': box}
            for box, s in zip(pt_ph_res.boxes.xyxy.cpu().tolist(), pt_ph_res.boxes.conf.cpu().tolist())
        ]
        ort_phones = decode_phone_outputs(phone_ort.run(None, {'images': inp}), meta, conf_thr=conf_thr, nms_iou=nms_iou)
        if len(pt_phones) != len(ort_phones):
            raise AssertionError(f'{img_id}: phone count mismatch pt={len(pt_phones)} ort={len(ort_phones)}')

        used = set()
        for pb in pt_phones:
            best_j = max(
                (j for j in range(len(ort_phones)) if j not in used),
                key=lambda j: _box_iou(pb['xyxy'], ort_phones[j]['xyxy']),
            )
            used.add(best_j)
            ob = ort_phones[best_j]
            max_phone_box_diff = max(max_phone_box_diff, max(abs(a - b) for a, b in zip(pb['xyxy'], ob['xyxy'])))
            max_phone_conf_diff = max(max_phone_conf_diff, abs(pb['confidence'] - ob['confidence']))

        # 2. Pose detector comparison
        pt_ps_res = pose_pt.predict(
            lb_bgr, imgsz=imgsz, conf=pose_conf_thr, iou=nms_iou, device='cpu', verbose=False
        )[0]
        pt_person = extract_primary_person(pt_ps_res)

        ort_boxes, ort_confs, ort_kxy, ort_kcf = decode_pose_outputs(
            pose_ort.run(None, {'images': inp}), meta, conf_thr=pose_conf_thr, nms_iou=nms_iou
        )
        ort_person = extract_primary_person_from_arrays(
            ort_boxes, ort_confs, ort_kxy, ort_kcf, min_person_conf=pose_conf_thr
        )
        if (pt_person is None) != (ort_person is None):
            raise AssertionError(f'{img_id}: primary person mismatch pt={pt_person is not None} ort={ort_person is not None}')

        if pt_person is not None and ort_person is not None:
            max_person_box_diff = max(
                max_person_box_diff,
                max(abs(a - b) for a, b in zip(pt_person['box'], ort_person['box'])),
            )
            max_person_conf_diff = max(max_person_conf_diff, abs(pt_person['conf'] - ort_person['conf']))

            pt_kxy = pt_ps_res.keypoints.xy.cpu().tolist()
            pt_kcf = pt_ps_res.keypoints.conf.cpu().tolist()
            # Compare primary person keypoints directly by matching largest box
            pt_boxes_all = pt_ps_res.boxes.xyxy.cpu().tolist()
            pt_confs_all = pt_ps_res.boxes.conf.cpu().tolist()
            pt_best = max(
                (i for i, c in enumerate(pt_confs_all) if c >= pose_conf_thr),
                key=lambda i: (pt_boxes_all[i][2] - pt_boxes_all[i][0]) * (pt_boxes_all[i][3] - pt_boxes_all[i][1]),
            )
            ort_best = max(
                (i for i, c in enumerate(ort_confs) if c >= pose_conf_thr),
                key=lambda i: (ort_boxes[i][2] - ort_boxes[i][0]) * (ort_boxes[i][3] - ort_boxes[i][1]),
            )
            for k in range(17):
                dx = abs(pt_kxy[pt_best][k][0] - ort_kxy[ort_best][k][0])
                dy = abs(pt_kxy[pt_best][k][1] - ort_kxy[ort_best][k][1])
                dc = abs(pt_kcf[pt_best][k] - ort_kcf[ort_best][k])
                max_kpt_coord_diff = max(max_kpt_coord_diff, dx, dy)
                max_kpt_conf_diff = max(max_kpt_conf_diff, dc)

        # 3. Scenario C classification agreement
        pt_sc = classify_phones_with_pose(pt_phones, pt_person, conf_thr=conf_thr, require_wrist=False)
        ort_sc = classify_phones_with_pose(ort_phones, ort_person, conf_thr=conf_thr, require_wrist=False)
        pt_labels = sorted(d['class_name'] for d in pt_sc['detections'])
        ort_labels = sorted(d['class_name'] for d in ort_sc['detections'])
        if pt_labels != ort_labels:
            raise AssertionError(f'{img_id}: Scenario C label mismatch pt={pt_labels} ort={ort_labels}')

        details.append({
            'id': img_id,
            'phone_count': len(pt_phones),
            'labels': pt_labels,
        })

    if max_phone_box_diff >= 0.5:
        raise AssertionError(f'Phone box diff {max_phone_box_diff:.4f} >= 0.5 px')
    if max_phone_conf_diff >= 1e-3:
        raise AssertionError(f'Phone conf diff {max_phone_conf_diff:.6f} >= 1e-3')
    if max_person_box_diff >= 0.5:
        raise AssertionError(f'Person box diff {max_person_box_diff:.4f} >= 0.5 px')
    if max_person_conf_diff >= 1e-3:
        raise AssertionError(f'Person conf diff {max_person_conf_diff:.6f} >= 1e-3')
    if max_kpt_coord_diff >= 0.5:
        raise AssertionError(f'Keypoint coord diff {max_kpt_coord_diff:.4f} >= 0.5 px')
    if max_kpt_conf_diff >= 1e-3:
        raise AssertionError(f'Keypoint conf diff {max_kpt_conf_diff:.6f} >= 1e-3')

    return {
        'checked_images': len(samples),
        'max_phone_box_diff_px': round(max_phone_box_diff, 5),
        'max_phone_conf_diff': round(max_phone_conf_diff, 6),
        'max_person_box_diff_px': round(max_person_box_diff, 5),
        'max_person_conf_diff': round(max_person_conf_diff, 6),
        'max_kpt_coord_diff_px': round(max_kpt_coord_diff, 5),
        'max_kpt_conf_diff': round(max_kpt_conf_diff, 6),
        'scenario_c_agreement': '100%',
        'samples': details,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        '--output-dir',
        type=Path,
        default=HERE / 'artifacts' / 'onnx',
        help='Directory to write exported ONNX files and equivalence report',
    )
    parser.add_argument('--opset', type=int, default=12)
    parser.add_argument('--skip-verify', action='store_true')
    args = parser.parse_args()

    out_dir = args.output_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    imgsz = current_config.imgsz()
    conf_thr = current_config.scenario_c_confidence()
    nms_iou = current_config.nms_iou()
    phone_pt = current_config.scenario_c_phone_weights(verify=True)
    pose_pt = current_config.scenario_c_pose_weights(verify=True)

    phone_onnx = out_dir / 'phone_v1_rknn.onnx'
    pose_onnx = out_dir / 'yolo11n_pose_rknn.onnx'

    print(f'Exporting phone_v1 ({phone_pt.name}) -> {phone_onnx} (opset={args.opset})', flush=True)
    phone_meta = export_split_onnx(phone_pt, phone_onnx, task='detect', imgsz=imgsz, opset=args.opset)
    print(f'Exporting yolo11n-pose ({pose_pt.name}) -> {pose_onnx} (opset={args.opset})', flush=True)
    pose_meta = export_split_onnx(pose_pt, pose_onnx, task='pose', imgsz=imgsz, opset=args.opset)

    report = {
        'opset': args.opset,
        'imgsz': imgsz,
        'phone_onnx': phone_meta,
        'pose_onnx': pose_meta,
    }
    if not args.skip_verify:
        print('Verifying ONNX numerical equivalence against PyTorch .pt on 5 val images...', flush=True)
        eq = verify_onnx_equivalence(
            phone_pt_path=phone_pt,
            pose_pt_path=pose_pt,
            phone_onnx_path=phone_onnx,
            pose_onnx_path=pose_onnx,
            conf_thr=conf_thr,
            pose_conf_thr=0.25,
            nms_iou=nms_iou,
            imgsz=imgsz,
        )
        report['equivalence'] = eq
        print(
            f"Equivalence PASS: phone_box<={eq['max_phone_box_diff_px']}px, "
            f"phone_conf<={eq['max_phone_conf_diff']}, "
            f"kpt<={eq['max_kpt_coord_diff_px']}px, "
            f"Scenario C={eq['scenario_c_agreement']}",
            flush=True,
        )
    write_json(out_dir / 'onnx_export_report.json', report)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
