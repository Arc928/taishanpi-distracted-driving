"""ctypes wrapper for librknn_zc.so (RK3566 zero-copy DMA inference + native decode)."""
from __future__ import annotations

import ctypes
from pathlib import Path

import numpy as np


class RknnZcDet(ctypes.Structure):
    _fields_ = [
        ('x1', ctypes.c_float),
        ('y1', ctypes.c_float),
        ('x2', ctypes.c_float),
        ('y2', ctypes.c_float),
        ('score', ctypes.c_float),
    ]


class RknnZcPose(ctypes.Structure):
    _fields_ = [
        ('x1', ctypes.c_float),
        ('y1', ctypes.c_float),
        ('x2', ctypes.c_float),
        ('y2', ctypes.c_float),
        ('score', ctypes.c_float),
        ('kpts', (ctypes.c_float * 3) * 17),
    ]


def default_lib_path() -> Path:
    return Path(__file__).resolve().parent / 'librknn_zc.so'


def _bind_lib(lib: ctypes.CDLL) -> ctypes.CDLL:
    lib.rknn_zc_last_error.argtypes = []
    lib.rknn_zc_last_error.restype = ctypes.c_char_p

    lib.rknn_zc_open.argtypes = [ctypes.c_char_p, ctypes.c_int]
    lib.rknn_zc_open.restype = ctypes.c_void_p

    lib.rknn_zc_input_ptr.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_int),
    ]
    lib.rknn_zc_input_ptr.restype = ctypes.c_void_p

    lib.rknn_zc_infer_phone.argtypes = [
        ctypes.c_void_p,
        ctypes.c_float,
        ctypes.c_float,
        ctypes.c_float,
        ctypes.c_float,
        ctypes.c_float,
        ctypes.c_float,
        ctypes.c_float,
        ctypes.POINTER(RknnZcDet),
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
    ]
    lib.rknn_zc_infer_phone.restype = ctypes.c_int

    lib.rknn_zc_infer_pose.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_float,
        ctypes.c_float,
        ctypes.c_float,
        ctypes.c_float,
        ctypes.c_float,
        ctypes.c_float,
        ctypes.c_float,
        ctypes.POINTER(RknnZcPose),
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
    ]
    lib.rknn_zc_infer_pose.restype = ctypes.c_int

    lib.rknn_zc_close.argtypes = [ctypes.c_void_p]
    lib.rknn_zc_close.restype = None
    return lib


def is_rknn_zc_available(lib_path: Path | None = None) -> bool:
    path = default_lib_path() if lib_path is None else Path(lib_path)
    if not path.is_file():
        return False
    try:
        _bind_lib(ctypes.CDLL(str(path)))
        return True
    except OSError:
        return False


class RknnZeroCopyPair:
    """Pair of zero-copy RKNN DMA contexts for Stage-1 phone and Stage-2 pose models."""

    def __init__(
        self,
        phone_model_path: str | Path,
        pose_model_path: str | Path,
        lib_path: Path | None = None,
        max_dets: int = 64,
        max_poses: int = 16,
    ) -> None:
        resolved_lib = default_lib_path() if lib_path is None else Path(lib_path)
        if not resolved_lib.is_file():
            raise FileNotFoundError(
                f'Zero-copy library not found: {resolved_lib}. Run ./build_rknn_zc.sh on the board first.'
            )
        self._lib = _bind_lib(ctypes.CDLL(str(resolved_lib)))
        self._phone_ptr = None
        self._pose_ptr = None
        self._closed = False
        self._max_dets = int(max_dets)
        self._max_poses = int(max_poses)

        self._phone_ptr = self._lib.rknn_zc_open(str(phone_model_path).encode('utf-8'), 0)
        if not self._phone_ptr:
            raise RuntimeError(self._last_error())

        self._pose_ptr = self._lib.rknn_zc_open(str(pose_model_path).encode('utf-8'), 1)
        if not self._pose_ptr:
            err = self._last_error()
            self._lib.rknn_zc_close(self._phone_ptr)
            self._phone_ptr = None
            raise RuntimeError(err)

        h = ctypes.c_int()
        w = ctypes.c_int()
        c = ctypes.c_int()
        nbytes = ctypes.c_int()
        ptr = self._lib.rknn_zc_input_ptr(
            self._phone_ptr, ctypes.byref(h), ctypes.byref(w), ctypes.byref(c), ctypes.byref(nbytes)
        )
        if not ptr:
            err = self._last_error()
            self.close()
            raise RuntimeError(err)

        self._in_ptr = int(ptr)
        self._in_shape = (1, int(h.value), int(w.value), int(c.value))
        self._in_bytes = int(nbytes.value)
        self._det_buf = (RknnZcDet * self._max_dets)()
        self._pose_buf = (RknnZcPose * self._max_poses)()
        self._npu_ms = ctypes.c_float()
        self._post_ms = ctypes.c_float()

    def _last_error(self) -> str:
        msg = self._lib.rknn_zc_last_error()
        return msg.decode('utf-8', errors='replace') if msg else 'Unknown rknn_zc error'

    def phone_input_buffer(self) -> np.ndarray:
        """Return a writable C-contiguous NumPy view backed directly by phone NPU DMA memory."""
        if self._closed or not self._phone_ptr:
            raise RuntimeError('RknnZeroCopyPair is closed')
        arr_type = ctypes.c_uint8 * self._in_bytes
        return np.ctypeslib.as_array(arr_type.from_address(self._in_ptr)).reshape(self._in_shape)

    def infer_phone(
        self,
        meta: dict,
        conf_thr: float,
        nms_iou: float,
    ) -> tuple[list[dict], float, float]:
        if self._closed or not self._phone_ptr:
            raise RuntimeError('RknnZeroCopyPair is closed')
        n = self._lib.rknn_zc_infer_phone(
            self._phone_ptr,
            float(conf_thr),
            float(nms_iou),
            float(meta['ratio']),
            float(meta['pad_x']),
            float(meta['pad_y']),
            float(meta['orig_w']),
            float(meta['orig_h']),
            self._det_buf,
            self._max_dets,
            ctypes.byref(self._npu_ms),
            ctypes.byref(self._post_ms),
        )
        if n < 0:
            raise RuntimeError(self._last_error())
        dets = [
            {
                'confidence': float(self._det_buf[i].score),
                'xyxy': [
                    float(self._det_buf[i].x1),
                    float(self._det_buf[i].y1),
                    float(self._det_buf[i].x2),
                    float(self._det_buf[i].y2),
                ],
            }
            for i in range(n)
        ]
        return dets, float(self._npu_ms.value), float(self._post_ms.value)

    def infer_pose_from_phone_input(
        self,
        meta: dict,
        conf_thr: float,
        nms_iou: float,
    ) -> tuple[list[list[float]], list[float], list[list[list[float]]], list[list[float]], float, float]:
        if self._closed or not self._pose_ptr:
            raise RuntimeError('RknnZeroCopyPair is closed')
        n = self._lib.rknn_zc_infer_pose(
            self._pose_ptr,
            ctypes.c_void_p(self._in_ptr),
            self._in_bytes,
            float(conf_thr),
            float(nms_iou),
            float(meta['ratio']),
            float(meta['pad_x']),
            float(meta['pad_y']),
            float(meta['orig_w']),
            float(meta['orig_h']),
            self._pose_buf,
            self._max_poses,
            ctypes.byref(self._npu_ms),
            ctypes.byref(self._post_ms),
        )
        if n < 0:
            raise RuntimeError(self._last_error())
        boxes: list[list[float]] = []
        confs: list[float] = []
        kxy: list[list[list[float]]] = []
        kcf: list[list[float]] = []
        for i in range(n):
            p = self._pose_buf[i]
            boxes.append([float(p.x1), float(p.y1), float(p.x2), float(p.y2)])
            confs.append(float(p.score))
            person_xy: list[list[float]] = []
            person_cf: list[float] = []
            for k in range(17):
                person_xy.append([float(p.kpts[k][0]), float(p.kpts[k][1])])
                person_cf.append(float(p.kpts[k][2]))
            kxy.append(person_xy)
            kcf.append(person_cf)
        return boxes, confs, kxy, kcf, float(self._npu_ms.value), float(self._post_ms.value)

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        if self._phone_ptr:
            self._lib.rknn_zc_close(self._phone_ptr)
            self._phone_ptr = None
        if self._pose_ptr:
            self._lib.rknn_zc_close(self._pose_ptr)
            self._pose_ptr = None
