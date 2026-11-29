"""Pure NumPy + OpenCV preprocessing, split-head decoding, and NMS for RKNN YOLO11 models."""
from __future__ import annotations

import cv2
import numpy as np

STRIDES = (8, 16, 32)
REG_MAX = 16
DFL_PROJ = np.arange(REG_MAX, dtype=np.float32)


def letterbox_bgr(
    bgr: np.ndarray,
    imgsz: int = 640,
    color: tuple[int, int, int] = (114, 114, 114),
) -> tuple[np.ndarray, dict]:
    """Resize and pad a BGR image to square (imgsz, imgsz) preserving aspect ratio."""
    if bgr is None or bgr.ndim != 3 or bgr.shape[2] != 3:
        raise ValueError(f'Expected HxWx3 BGR image, got shape {None if bgr is None else bgr.shape}')
    orig_h, orig_w = bgr.shape[:2]
    ratio = min(imgsz / orig_h, imgsz / orig_w)
    new_w = int(round(orig_w * ratio))
    new_h = int(round(orig_h * ratio))
    if (orig_w, orig_h) != (new_w, new_h):
        resized = cv2.resize(bgr, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    else:
        resized = bgr

    dw = (imgsz - new_w) / 2.0
    dh = (imgsz - new_h) / 2.0
    top = int(round(dh - 0.1))
    bottom = int(round(dh + 0.1))
    left = int(round(dw - 0.1))
    right = int(round(dw + 0.1))
    padded = cv2.copyMakeBorder(resized, top, bottom, left, right, cv2.BORDER_CONSTANT, value=color)
    if padded.shape[:2] != (imgsz, imgsz):
        padded = cv2.resize(padded, (imgsz, imgsz), interpolation=cv2.INTER_LINEAR)
    meta = {
        'orig_h': int(orig_h),
        'orig_w': int(orig_w),
        'ratio': float(ratio),
        'pad_x': int(left),
        'pad_y': int(top),
        'imgsz': int(imgsz),
    }
    return padded, meta


def prepare_rknn_input(
    bgr: np.ndarray,
    imgsz: int = 640,
    color: tuple[int, int, int] = (114, 114, 114),
) -> tuple[np.ndarray, dict]:
    """Prepare uint8 NHWC RGB tensor (1, imgsz, imgsz, 3) for RKNN/RKNNLite models."""
    padded_bgr, meta = letterbox_bgr(bgr, imgsz=imgsz, color=color)
    rgb = cv2.cvtColor(padded_bgr, cv2.COLOR_BGR2RGB)
    tensor = np.ascontiguousarray(rgb[None], dtype=np.uint8)
    return tensor, meta


def prepare_onnx_input(
    bgr: np.ndarray,
    imgsz: int = 640,
    color: tuple[int, int, int] = (114, 114, 114),
) -> tuple[np.ndarray, dict]:
    """Prepare float32 NCHW RGB tensor (1, 3, imgsz, imgsz) normalized to [0, 1] for ONNXRuntime."""
    padded_bgr, meta = letterbox_bgr(bgr, imgsz=imgsz, color=color)
    rgb = cv2.cvtColor(padded_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    tensor = np.ascontiguousarray(np.transpose(rgb, (2, 0, 1))[None], dtype=np.float32)
    return tensor, meta


class LetterboxPreprocessor:
    """Reusable preallocated letterbox + RGB preprocessor avoiding per-frame buffer allocations."""

    def __init__(
        self,
        imgsz: int = 640,
        color: tuple[int, int, int] = (114, 114, 114),
        external_rknn_buf: np.ndarray | None = None,
    ) -> None:
        self.imgsz = int(imgsz)
        self.color = (int(color[0]), int(color[1]), int(color[2]))
        self._rgb_color = np.array((self.color[2], self.color[1], self.color[0]), dtype=np.uint8)
        if external_rknn_buf is not None:
            expected_shape = (1, self.imgsz, self.imgsz, 3)
            if (
                external_rknn_buf.shape != expected_shape
                or external_rknn_buf.dtype != np.uint8
                or not external_rknn_buf.flags.c_contiguous
            ):
                raise ValueError(
                    f'external_rknn_buf must be C-contiguous uint8 {expected_shape}, '
                    f'got {external_rknn_buf.shape} {external_rknn_buf.dtype} '
                    f'(c_contiguous={external_rknn_buf.flags.c_contiguous})'
                )
            self._rknn_buf = external_rknn_buf
        else:
            self._rknn_buf = np.empty((1, self.imgsz, self.imgsz, 3), dtype=np.uint8)
        self._onnx_buf: np.ndarray | None = None
        self._resize_buf: np.ndarray | None = None
        self._cached_shape: tuple[int, int] | None = None
        self._geom: dict | None = None

    def _ensure_shape(self, orig_h: int, orig_w: int) -> dict:
        key = (int(orig_h), int(orig_w))
        if self._cached_shape == key and self._geom is not None:
            return self._geom
        imgsz = self.imgsz
        ratio = min(imgsz / orig_h, imgsz / orig_w)
        new_w = int(round(orig_w * ratio))
        new_h = int(round(orig_h * ratio))
        dw = (imgsz - new_w) / 2.0
        dh = (imgsz - new_h) / 2.0
        top = int(round(dh - 0.1))
        bottom = int(round(dh + 0.1))
        left = int(round(dw - 0.1))
        right = int(round(dw + 0.1))
        exact_fit = (
            top >= 0
            and bottom >= 0
            and left >= 0
            and right >= 0
            and (top + new_h + bottom == imgsz)
            and (left + new_w + right == imgsz)
        )
        # Refill border color whenever input resolution changes so old pixels cannot leak.
        self._rknn_buf[...] = self._rgb_color
        if exact_fit and (orig_w, orig_h) != (new_w, new_h):
            self._resize_buf = np.empty((new_h, new_w, 3), dtype=np.uint8)
        else:
            self._resize_buf = None
        self._cached_shape = key
        self._geom = {
            'new_w': new_w,
            'new_h': new_h,
            'top': top,
            'left': left,
            'exact_fit': exact_fit,
            'meta': {
                'orig_h': int(orig_h),
                'orig_w': int(orig_w),
                'ratio': float(ratio),
                'pad_x': int(left),
                'pad_y': int(top),
                'imgsz': int(imgsz),
            },
        }
        return self._geom

    def prepare_rknn(self, bgr: np.ndarray) -> tuple[np.ndarray, dict]:
        """Write resized RGB image directly into the preallocated uint8 NHWC RKNN buffer."""
        if bgr is None or bgr.ndim != 3 or bgr.shape[2] != 3:
            raise ValueError(f'Expected HxWx3 BGR image, got shape {None if bgr is None else bgr.shape}')
        orig_h, orig_w = int(bgr.shape[0]), int(bgr.shape[1])
        geom = self._ensure_shape(orig_h, orig_w)
        if not geom['exact_fit']:
            fallback, meta = prepare_rknn_input(bgr, imgsz=self.imgsz, color=self.color)
            self._rknn_buf[...] = fallback
            return self._rknn_buf, meta
        new_w, new_h = geom['new_w'], geom['new_h']
        if (orig_w, orig_h) == (new_w, new_h):
            src = bgr
        else:
            cv2.resize(bgr, (new_w, new_h), dst=self._resize_buf, interpolation=cv2.INTER_LINEAR)
            src = self._resize_buf
        top, left = geom['top'], geom['left']
        roi = self._rknn_buf[0, top : top + new_h, left : left + new_w]
        out = cv2.cvtColor(src, cv2.COLOR_BGR2RGB, dst=roi)
        if out is not roi and not np.shares_memory(out, roi):
            roi[...] = out
        return self._rknn_buf, dict(geom['meta'])

    def prepare_onnx(self, bgr: np.ndarray) -> tuple[np.ndarray, dict]:
        """Write normalized float32 NCHW RGB tensor into a preallocated ONNX buffer."""
        rgb_u8, meta = self.prepare_rknn(bgr)
        if self._onnx_buf is None:
            self._onnx_buf = np.empty((1, 3, self.imgsz, self.imgsz), dtype=np.float32)
        self._onnx_buf[0] = np.transpose(rgb_u8[0], (2, 0, 1))
        np.divide(self._onnx_buf, np.float32(255.0), out=self._onnx_buf)
        return self._onnx_buf, meta


def scale_boxes(boxes_xyxy: np.ndarray, meta: dict) -> np.ndarray:
    """Map letterboxed [x1, y1, x2, y2] boxes back into original image coordinates."""
    if boxes_xyxy.size == 0:
        return boxes_xyxy.reshape(0, 4).astype(np.float32)
    out = boxes_xyxy.astype(np.float32).copy()
    ratio = float(meta['ratio'])
    pad_x = float(meta['pad_x'])
    pad_y = float(meta['pad_y'])
    orig_w = float(meta['orig_w'])
    orig_h = float(meta['orig_h'])
    out[:, [0, 2]] = np.clip((out[:, [0, 2]] - pad_x) / ratio, 0.0, orig_w)
    out[:, [1, 3]] = np.clip((out[:, [1, 3]] - pad_y) / ratio, 0.0, orig_h)
    return out


def scale_keypoints(kps_xy: np.ndarray, meta: dict) -> np.ndarray:
    """Map letterboxed (N, K, 2) keypoints back into original image coordinates."""
    if kps_xy.size == 0:
        return kps_xy.reshape(0, 17, 2).astype(np.float32)
    out = kps_xy.astype(np.float32).copy()
    ratio = float(meta['ratio'])
    pad_x = float(meta['pad_x'])
    pad_y = float(meta['pad_y'])
    orig_w = float(meta['orig_w'])
    orig_h = float(meta['orig_h'])
    out[:, :, 0] = np.clip((out[:, :, 0] - pad_x) / ratio, 0.0, orig_w)
    out[:, :, 1] = np.clip((out[:, :, 1] - pad_y) / ratio, 0.0, orig_h)
    return out


def nms_xyxy(boxes: np.ndarray, scores: np.ndarray, iou_thr: float) -> list[int]:
    """Greedy Non-Maximum Suppression for axis-aligned [x1, y1, x2, y2] boxes."""
    if len(boxes) == 0:
        return []
    x1 = boxes[:, 0]
    y1 = boxes[:, 1]
    x2 = boxes[:, 2]
    y2 = boxes[:, 3]
    areas = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
    order = scores.argsort(kind='stable')[::-1]
    keep: list[int] = []
    while order.size > 0:
        i = int(order[0])
        keep.append(i)
        if order.size == 1:
            break
        rest = order[1:]
        xx1 = np.maximum(x1[i], x1[rest])
        yy1 = np.maximum(y1[i], y1[rest])
        xx2 = np.minimum(x2[i], x2[rest])
        yy2 = np.minimum(y2[i], y2[rest])
        inter = np.maximum(0.0, xx2 - xx1) * np.maximum(0.0, yy2 - yy1)
        union = areas[i] + areas[rest] - inter + 1e-7
        ious = inter / union
        order = rest[ious <= iou_thr]
    return keep


def _dfl_decode(raw_dfl: np.ndarray) -> np.ndarray:
    """Decode (N, 4, 16) DFL logits via softmax expectation into (N, 4) ltrb distances."""
    shifted = raw_dfl - np.max(raw_dfl, axis=2, keepdims=True)
    exp_val = np.exp(shifted)
    probs = exp_val / np.sum(exp_val, axis=2, keepdims=True)
    return np.matmul(probs, DFL_PROJ)


def _decode_scale_boxes(
    box_map: np.ndarray,
    xs: np.ndarray,
    ys: np.ndarray,
    stride: int,
) -> np.ndarray:
    """Decode DFL box head outputs at surviving grid coordinates (xs, ys)."""
    raw = box_map[0].transpose(1, 2, 0)[ys, xs].reshape(len(xs), 4, REG_MAX)
    ltrb = _dfl_decode(raw)
    cx = xs.astype(np.float32) + 0.5
    cy = ys.astype(np.float32) + 0.5
    x1 = (cx - ltrb[:, 0]) * stride
    y1 = (cy - ltrb[:, 1]) * stride
    x2 = (cx + ltrb[:, 2]) * stride
    y2 = (cy + ltrb[:, 3]) * stride
    return np.stack([x1, y1, x2, y2], axis=1)


def decode_phone_outputs(
    outputs: list[np.ndarray],
    meta: dict,
    conf_thr: float = 0.40,
    nms_iou: float = 0.50,
) -> list[dict]:
    """Decode 6-tensor split-head YOLO11n detection outputs into original-coordinate dicts."""
    if len(outputs) != 6:
        raise ValueError(f'Expected 6 split-head phone outputs, got {len(outputs)}')
    imgsz = int(meta['imgsz'])
    validated: list[tuple[int, np.ndarray, np.ndarray]] = []
    for i, stride in enumerate(STRIDES):
        hw = imgsz // stride
        box_raw = np.asarray(outputs[2 * i])
        cls_raw = np.asarray(outputs[2 * i + 1])
        if box_raw.shape != (1, 4 * REG_MAX, hw, hw):
            raise ValueError(f'Phone box output[{2 * i}] shape {box_raw.shape} != (1, 64, {hw}, {hw})')
        if cls_raw.shape != (1, 1, hw, hw):
            raise ValueError(f'Phone cls output[{2 * i + 1}] shape {cls_raw.shape} != (1, 1, {hw}, {hw})')
        validated.append((stride, box_raw, cls_raw))

    boxes_parts: list[np.ndarray] = []
    scores_parts: list[np.ndarray] = []
    for stride, box_raw, cls_raw in validated:
        cls_map = cls_raw if cls_raw.dtype == np.float32 else cls_raw.astype(np.float32)
        scores_grid = cls_map[0, 0]
        if float(scores_grid.max()) < conf_thr:
            continue
        ys, xs = np.where(scores_grid >= conf_thr)
        if len(xs) == 0:
            continue
        box_map = box_raw if box_raw.dtype == np.float32 else box_raw.astype(np.float32)
        boxes_parts.append(_decode_scale_boxes(box_map, xs, ys, stride))
        scores_parts.append(scores_grid[ys, xs].astype(np.float32))

    if not boxes_parts:
        return []
    all_boxes = np.concatenate(boxes_parts, axis=0)
    all_scores = np.concatenate(scores_parts, axis=0)
    keep = nms_xyxy(all_boxes, all_scores, nms_iou)
    orig_boxes = scale_boxes(all_boxes[keep], meta)
    return [
        {
            'confidence': float(all_scores[idx]),
            'xyxy': [float(v) for v in orig_boxes[j]],
        }
        for j, idx in enumerate(keep)
    ]


def decode_pose_outputs(
    outputs: list[np.ndarray],
    meta: dict,
    conf_thr: float = 0.25,
    nms_iou: float = 0.50,
) -> tuple[list[list[float]], list[float], list[list[list[float]]], list[list[float]]]:
    """Decode 9-tensor split-head YOLO11n-pose outputs into Scenario C array inputs."""
    if len(outputs) != 9:
        raise ValueError(f'Expected 9 split-head pose outputs, got {len(outputs)}')
    imgsz = int(meta['imgsz'])
    validated: list[tuple[int, np.ndarray, np.ndarray, np.ndarray]] = []
    for i, stride in enumerate(STRIDES):
        hw = imgsz // stride
        box_raw = np.asarray(outputs[3 * i])
        cls_raw = np.asarray(outputs[3 * i + 1])
        kpt_raw = np.asarray(outputs[3 * i + 2])
        if box_raw.shape != (1, 4 * REG_MAX, hw, hw):
            raise ValueError(f'Pose box output[{3 * i}] shape {box_raw.shape} != (1, 64, {hw}, {hw})')
        if cls_raw.shape != (1, 1, hw, hw):
            raise ValueError(f'Pose cls output[{3 * i + 1}] shape {cls_raw.shape} != (1, 1, {hw}, {hw})')
        if kpt_raw.shape != (1, 51, hw, hw):
            raise ValueError(f'Pose kpt output[{3 * i + 2}] shape {kpt_raw.shape} != (1, 51, {hw}, {hw})')
        validated.append((stride, box_raw, cls_raw, kpt_raw))

    boxes_parts: list[np.ndarray] = []
    scores_parts: list[np.ndarray] = []
    kpts_parts: list[np.ndarray] = []
    xs_parts: list[np.ndarray] = []
    ys_parts: list[np.ndarray] = []
    strides_parts: list[np.ndarray] = []

    for stride, box_raw, cls_raw, kpt_raw in validated:
        cls_map = cls_raw if cls_raw.dtype == np.float32 else cls_raw.astype(np.float32)
        scores_grid = cls_map[0, 0]
        if float(scores_grid.max()) < conf_thr:
            continue
        ys, xs = np.where(scores_grid >= conf_thr)
        if len(xs) == 0:
            continue
        box_map = box_raw if box_raw.dtype == np.float32 else box_raw.astype(np.float32)
        kpt_map = kpt_raw if kpt_raw.dtype == np.float32 else kpt_raw.astype(np.float32)
        boxes_parts.append(_decode_scale_boxes(box_map, xs, ys, stride))
        scores_parts.append(scores_grid[ys, xs].astype(np.float32))
        kpts_parts.append(kpt_map[0].transpose(1, 2, 0)[ys, xs].astype(np.float32))
        xs_parts.append(xs.astype(np.float32))
        ys_parts.append(ys.astype(np.float32))
        strides_parts.append(np.full(len(xs), float(stride), dtype=np.float32))

    if not boxes_parts:
        return [], [], [], []

    all_boxes = np.concatenate(boxes_parts, axis=0)
    all_scores = np.concatenate(scores_parts, axis=0)
    all_raw_kpts = np.concatenate(kpts_parts, axis=0)
    all_xs = np.concatenate(xs_parts, axis=0)
    all_ys = np.concatenate(ys_parts, axis=0)
    all_strides = np.concatenate(strides_parts, axis=0)

    keep = nms_xyxy(all_boxes, all_scores, nms_iou)
    kept_raw = all_raw_kpts[keep].reshape(-1, 17, 3)
    kept_xs = all_xs[keep][:, None]
    kept_ys = all_ys[keep][:, None]
    kept_strides = all_strides[keep][:, None]

    kx = (kept_raw[:, :, 0] * 2.0 + kept_xs) * kept_strides
    ky = (kept_raw[:, :, 1] * 2.0 + kept_ys) * kept_strides
    kv = 1.0 / (1.0 + np.exp(-np.clip(kept_raw[:, :, 2], -50.0, 50.0)))

    orig_boxes = scale_boxes(all_boxes[keep], meta)
    orig_kpts = scale_keypoints(np.stack([kx, ky], axis=-1), meta)
    return (
        orig_boxes.tolist(),
        all_scores[keep].astype(float).tolist(),
        orig_kpts.tolist(),
        kv.astype(float).tolist(),
    )
