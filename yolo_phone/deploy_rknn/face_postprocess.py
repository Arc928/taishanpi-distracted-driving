"""Pure NumPy + OpenCV preprocessing and decoding for RetinaFace_mobile320 and 2d106det."""
from __future__ import annotations

from functools import lru_cache
from itertools import product
import math

import cv2
import numpy as np

if __package__:
    from .rknn_postprocess import letterbox_bgr, nms_xyxy
else:
    from rknn_postprocess import letterbox_bgr, nms_xyxy  # type: ignore[import-not-found]

RETINAFACE_SIZE = 320
LANDMARK_SIZE = 192
LANDMARK_SCALE_FACTOR = 1.5
RETINAFACE_MEAN_BGR = np.array([104.0, 117.0, 123.0], dtype=np.float32)


@lru_cache(maxsize=4)
def generate_retinaface_priors(image_size: tuple[int, int] = (RETINAFACE_SIZE, RETINAFACE_SIZE)) -> np.ndarray:
    """Generate RetinaFace anchor priors of shape (4200, 4) for 320x320 input."""
    img_h, img_w = int(image_size[0]), int(image_size[1])
    min_sizes = ((16, 32), (64, 128), (256, 512))
    steps = (8, 16, 32)
    anchors: list[list[float]] = []
    for step, sizes in zip(steps, min_sizes):
        fh = math.ceil(img_h / step)
        fw = math.ceil(img_w / step)
        for i, j in product(range(fh), range(fw)):
            cx = (j + 0.5) * step / float(img_w)
            cy = (i + 0.5) * step / float(img_h)
            for ms in sizes:
                anchors.append([cx, cy, ms / float(img_w), ms / float(img_h)])
    return np.asarray(anchors, dtype=np.float32)


def prepare_retinaface_onnx(
    bgr: np.ndarray,
    imgsz: int = RETINAFACE_SIZE,
) -> tuple[np.ndarray, dict]:
    """Prepare float32 NCHW BGR tensor with Caffe mean subtraction for RetinaFace_mobile320.onnx."""
    padded_bgr, meta = letterbox_bgr(bgr, imgsz=imgsz)
    norm = padded_bgr.astype(np.float32) - RETINAFACE_MEAN_BGR
    tensor = np.ascontiguousarray(np.transpose(norm, (2, 0, 1))[None], dtype=np.float32)
    return tensor, meta


def prepare_retinaface_rknn(
    bgr: np.ndarray,
    imgsz: int = RETINAFACE_SIZE,
) -> tuple[np.ndarray, dict]:
    """Prepare uint8 NHWC BGR tensor for RKNN RetinaFace (paired with mean=[104,117,123], std=[1,1,1])."""
    padded_bgr, meta = letterbox_bgr(bgr, imgsz=imgsz)
    tensor = np.ascontiguousarray(padded_bgr[None], dtype=np.uint8)
    return tensor, meta


def _split_retinaface_outputs(outputs: list[np.ndarray], num_priors: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if len(outputs) != 3:
        raise ValueError(f'Expected 3 RetinaFace outputs, got {len(outputs)}')
    by_dim: dict[int, np.ndarray] = {}
    for arr in outputs:
        a = np.asarray(arr, dtype=np.float32)
        if a.ndim == 3 and a.shape[0] == 1:
            a = a[0]
        if a.ndim != 2 or a.shape[0] != num_priors or a.shape[1] not in (2, 4, 10):
            raise ValueError(f'Unexpected RetinaFace output shape {arr.shape}, expected ({num_priors}, 2|4|10)')
        by_dim[int(a.shape[1])] = a
    if set(by_dim.keys()) != {2, 4, 10}:
        raise ValueError(f'RetinaFace outputs must have last dims {{4, 2, 10}}, got {sorted(by_dim.keys())}')
    return by_dim[4], by_dim[2], by_dim[10]


def decode_retinaface_outputs(
    outputs: list[np.ndarray],
    meta: dict,
    conf_thr: float = 0.50,
    nms_iou: float = 0.40,
) -> list[dict]:
    """Decode RetinaFace loc/conf/landm heads back into original image coordinates."""
    imgsz = int(meta['imgsz'])
    priors = generate_retinaface_priors((imgsz, imgsz))
    loc, conf, landm = _split_retinaface_outputs(outputs, priors.shape[0])

    cmin = float(conf.min())
    cmax = float(conf.max())
    if cmin < -1e-4 or cmax > 1.0001:
        shifted = conf - np.max(conf, axis=1, keepdims=True)
        exp = np.exp(shifted)
        conf = exp / np.sum(exp, axis=1, keepdims=True)

    scores = conf[:, 1]
    keep_mask = scores >= float(conf_thr)
    if not np.any(keep_mask):
        return []

    loc_m = loc[keep_mask]
    pri_m = priors[keep_mask]
    lm_m = landm[keep_mask]
    sc_m = scores[keep_mask]

    variances = (0.1, 0.2)
    cxcy = pri_m[:, :2] + loc_m[:, :2] * variances[0] * pri_m[:, 2:]
    wh = pri_m[:, 2:] * np.exp(loc_m[:, 2:] * variances[1])
    boxes = np.concatenate((cxcy - 0.5 * wh, cxcy + 0.5 * wh), axis=1) * float(imgsz)

    ratio = float(meta['ratio'])
    pad_x = float(meta['pad_x'])
    pad_y = float(meta['pad_y'])
    orig_w = float(meta['orig_w'])
    orig_h = float(meta['orig_h'])

    boxes[:, [0, 2]] = np.clip((boxes[:, [0, 2]] - pad_x) / ratio, 0.0, orig_w)
    boxes[:, [1, 3]] = np.clip((boxes[:, [1, 3]] - pad_y) / ratio, 0.0, orig_h)

    lms = np.zeros((lm_m.shape[0], 5, 2), dtype=np.float32)
    for k in range(5):
        pts = (pri_m[:, :2] + lm_m[:, 2 * k : 2 * k + 2] * variances[0] * pri_m[:, 2:]) * float(imgsz)
        lms[:, k, 0] = np.clip((pts[:, 0] - pad_x) / ratio, 0.0, orig_w)
        lms[:, k, 1] = np.clip((pts[:, 1] - pad_y) / ratio, 0.0, orig_h)

    kept = nms_xyxy(boxes, sc_m, iou_thr=float(nms_iou))
    results: list[dict] = []
    for idx in kept:
        results.append({
            'xyxy': [float(v) for v in boxes[idx].tolist()],
            'confidence': float(sc_m[idx]),
            'kps5': [[float(p[0]), float(p[1])] for p in lms[idx].tolist()],
        })
    return results


def _box_iou(a: list[float], b: list[float]) -> float:
    x1 = max(float(a[0]), float(b[0]))
    y1 = max(float(a[1]), float(b[1]))
    x2 = min(float(a[2]), float(b[2]))
    y2 = min(float(a[3]), float(b[3]))
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, float(a[2]) - float(a[0])) * max(0.0, float(a[3]) - float(a[1]))
    area_b = max(0.0, float(b[2]) - float(b[0])) * max(0.0, float(b[3]) - float(b[1]))
    return inter / max(1e-7, area_a + area_b - inter)


def pick_primary_face(
    faces: list[dict],
    prefer_box: list[float] | None = None,
    min_size_px: float = 28.0,
) -> dict | None:
    """Select the primary driver face (largest valid face, biased toward tracked prefer_box)."""
    best: dict | None = None
    best_score = -1.0
    for face in faces:
        x1, y1, x2, y2 = face['xyxy']
        w = max(0.0, float(x2) - float(x1))
        h = max(0.0, float(y2) - float(y1))
        if w < min_size_px or h < min_size_px:
            continue
        area = w * h
        score = area * (1.0 + 3.0 * _box_iou(face['xyxy'], prefer_box)) if prefer_box is not None else area
        if score > best_score:
            best_score = score
            best = face
    return best


def face_box_from_landmarks(
    lmk106: np.ndarray,
    img_w: int,
    img_h: int,
    side_pad: float = 0.04,
    top_pad: float = 0.18,
    bottom_pad: float = 0.04,
) -> list[float]:
    """Estimate a RetinaFace-compatible face box from 106 landmarks for inter-frame tracking."""
    pts = np.asarray(lmk106, dtype=np.float32)
    x1, y1 = pts.min(axis=0)
    x2, y2 = pts.max(axis=0)
    w = max(1.0, float(x2 - x1))
    h = max(1.0, float(y2 - y1))
    bx1 = max(0.0, float(x1) - side_pad * w)
    by1 = max(0.0, float(y1) - top_pad * h)
    bx2 = min(float(img_w), float(x2) + side_pad * w)
    by2 = min(float(img_h), float(y2) + bottom_pad * h)
    return [bx1, by1, bx2, by2]


def prepare_landmark_crop(
    bgr: np.ndarray,
    face_box: list[float],
    input_size: int = LANDMARK_SIZE,
    scale_factor: float = LANDMARK_SCALE_FACTOR,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Warp loose centered face crop to input_size x input_size matching InsightFace alignment."""
    if bgr is None or bgr.ndim != 3 or bgr.shape[2] != 3:
        raise ValueError(f'Expected HxWx3 BGR image, got shape {None if bgr is None else bgr.shape}')
    x1, y1, x2, y2 = [float(v) for v in face_box]
    w = max(1.0, x2 - x1)
    h = max(1.0, y2 - y1)
    cx = 0.5 * (x1 + x2)
    cy = 0.5 * (y1 + y2)
    scale = float(input_size) / max(1.0, max(w, h) * float(scale_factor))
    half = 0.5 * float(input_size)
    M = np.array(
        [
            [scale, 0.0, half - cx * scale],
            [0.0, scale, half - cy * scale],
        ],
        dtype=np.float32,
    )
    IM = cv2.invertAffineTransform(M).astype(np.float32)
    crop_bgr = cv2.warpAffine(bgr, M, (int(input_size), int(input_size)), borderValue=0.0)
    return crop_bgr, M, IM


def prepare_landmark_onnx(crop_bgr: np.ndarray) -> np.ndarray:
    """Prepare float32 NCHW RGB [0..255] tensor for 2d106det.onnx (Sub 127.5 / Mul 0.0078125 embedded)."""
    rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
    return np.ascontiguousarray(np.transpose(rgb.astype(np.float32), (2, 0, 1))[None], dtype=np.float32)


def prepare_landmark_rknn(crop_bgr: np.ndarray) -> np.ndarray:
    """Prepare uint8 NHWC RGB tensor for RKNN 2d106det (paired with mean=[0,0,0], std=[1,1,1])."""
    rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
    return np.ascontiguousarray(rgb[None], dtype=np.uint8)


def decode_landmark106_outputs(
    outputs: list[np.ndarray] | np.ndarray,
    IM: np.ndarray,
    input_size: int = LANDMARK_SIZE,
) -> np.ndarray:
    """Decode (1, 212) 2d106det output via inverse affine IM to (106, 2) image coordinates."""
    raw = outputs[0] if isinstance(outputs, (list, tuple)) else outputs
    arr = np.asarray(raw, dtype=np.float32).reshape(-1)
    if arr.size != 212:
        raise ValueError(f'Expected 212 floats for 106 2D landmarks, got size {arr.size}')
    pts = arr.reshape(106, 2).copy()
    pts = (pts + 1.0) * (0.5 * float(input_size))
    ones = np.ones((106, 1), dtype=np.float32)
    hom = np.hstack([pts, ones])
    orig_pts = (np.asarray(IM, dtype=np.float32) @ hom.T).T
    return np.ascontiguousarray(orig_pts, dtype=np.float32)
