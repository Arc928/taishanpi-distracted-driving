"""Pure NumPy + OpenCV driver facial metrics (EAR, MAR, 3D head pose) and baseline calibrator."""
from __future__ import annotations

import math

import cv2
import numpy as np

# Empirically verified 2d106det.onnx landmark topology indices:
# Image-left eye (subject right eye): 35 outer, 39 inner, upper (41, 40, 42), lower (36, 33, 37)
EYE_LEFT_6 = (35, 41, 42, 39, 37, 36)
EYE_LEFT_POLY = (35, 41, 40, 42, 39, 37, 33, 36)

# Image-right eye (subject left eye): 89 inner, 93 outer, upper (95, 94, 96), lower (90, 87, 91)
EYE_RIGHT_6 = (89, 95, 96, 93, 91, 90)
EYE_RIGHT_POLY = (89, 95, 94, 96, 93, 91, 87, 90)

# Mouth corners and inner vertical lip pairs (verified on open-mouth 3MDAD faces)
MOUTH_CORNERS = (52, 61)
MOUTH_VERT_PAIRS = ((66, 54), (62, 60), (70, 57))
MOUTH_OUTER_POLY = (52, 64, 63, 71, 67, 68, 61, 58, 59, 53, 56, 55)
MOUTH_INNER_POLY = (65, 66, 62, 70, 69, 57, 60, 54)

# 6 canonical PnP anchors: nose tip (86), chin (0), eye outers (35, 93), mouth corners (52, 61)
NOSE_TIP_IDX = 86
CHIN_IDX = 0
PNP_6_INDICES = (86, 0, 35, 93, 52, 61)

# OpenCV camera coords (+X right, +Y down, +Z into scene away from camera)
CANONICAL_FACE_3D = np.array(
    [
        [0.0, 0.0, 0.0],          # nose tip (86)
        [0.0, 330.0, 65.0],       # chin (0)
        [-225.0, -170.0, 135.0],  # left eye outer (35)
        [225.0, -170.0, 135.0],   # right eye outer (93)
        [-150.0, 150.0, 125.0],   # left mouth corner (52)
        [150.0, 150.0, 125.0],    # right mouth corner (61)
    ],
    dtype=np.float64,
)


def compute_ear(pts_6: np.ndarray) -> float:
    """Compute Eye Aspect Ratio from 6 ordered eye contour points [p1..p6]."""
    pts = np.asarray(pts_6, dtype=np.float64)
    if pts.shape != (6, 2):
        raise ValueError(f'Expected (6, 2) eye points, got {pts.shape}')
    horiz = float(math.hypot(pts[3, 0] - pts[0, 0], pts[3, 1] - pts[0, 1]))
    if horiz <= 1e-6:
        return 0.0
    v1 = float(math.hypot(pts[1, 0] - pts[5, 0], pts[1, 1] - pts[5, 1]))
    v2 = float(math.hypot(pts[2, 0] - pts[4, 0], pts[2, 1] - pts[4, 1]))
    return (v1 + v2) / (2.0 * horiz)


def compute_mar(lmk106: np.ndarray) -> float:
    """Compute Mouth Aspect Ratio from 3 inner vertical lip pairs normalized by corner width."""
    pts = np.asarray(lmk106, dtype=np.float64)
    if pts.shape != (106, 2):
        raise ValueError(f'Expected (106, 2) landmarks, got {pts.shape}')
    c0, c1 = MOUTH_CORNERS
    width = float(math.hypot(pts[c1, 0] - pts[c0, 0], pts[c1, 1] - pts[c0, 1]))
    if width <= 1e-6:
        return 0.0
    vert_sum = 0.0
    for top_idx, bot_idx in MOUTH_VERT_PAIRS:
        vert_sum += float(math.hypot(pts[bot_idx, 0] - pts[top_idx, 0], pts[bot_idx, 1] - pts[top_idx, 1]))
    return (vert_sum / float(len(MOUTH_VERT_PAIRS))) / width


def _wrap_90(angle_deg: float) -> float:
    while angle_deg > 180.0:
        angle_deg -= 360.0
    while angle_deg < -180.0:
        angle_deg += 360.0
    if angle_deg > 90.0:
        angle_deg = 180.0 - angle_deg
    elif angle_deg < -90.0:
        angle_deg = -180.0 - angle_deg
    return float(angle_deg)


def _yaw_2d_proxy(pts: np.ndarray) -> float:
    le = pts[EYE_LEFT_6[0]]
    re = pts[EYE_RIGHT_6[3]]
    nose = pts[NOSE_TIP_IDX]
    iod = max(1e-6, float(math.hypot(re[0] - le[0], re[1] - le[1])))
    eye_mid_x = 0.5 * (float(le[0]) + float(re[0]))
    offset = (float(nose[0]) - eye_mid_x) / iod
    return float(max(-75.0, min(75.0, offset * 95.0)))


def estimate_head_pose(lmk106: np.ndarray, img_w: int, img_h: int) -> dict:
    """Estimate head yaw/pitch/roll in degrees via solvePnP.

    Sign convention:
      - pitch_deg < 0: nodding / looking down; pitch_deg > 0: looking up
      - yaw_deg   < 0: turned toward image-left; yaw_deg > 0: turned toward image-right
    """
    pts = np.asarray(lmk106, dtype=np.float64)
    if pts.shape != (106, 2):
        raise ValueError(f'Expected (106, 2) landmarks, got {pts.shape}')

    focal = float(max(1, max(int(img_w), int(img_h))))
    cam_matrix = np.array(
        [
            [focal, 0.0, 0.5 * float(img_w)],
            [0.0, focal, 0.5 * float(img_h)],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    dist_coeffs = np.zeros((4, 1), dtype=np.float64)
    pts_2d = np.asarray([pts[i] for i in PNP_6_INDICES], dtype=np.float64)
    yaw_proxy = _yaw_2d_proxy(pts)
    eye_span = max(20.0, float(math.hypot(pts[93, 0] - pts[35, 0], pts[93, 1] - pts[35, 1])))
    init_tz = max(800.0, min(15000.0, 450.0 * focal / eye_span))
    rvec_init = np.zeros((3, 1), dtype=np.float64)
    tvec_init = np.array([[0.0], [0.0], [init_tz]], dtype=np.float64)

    ok, rvec, tvec = cv2.solvePnP(
        CANONICAL_FACE_3D,
        pts_2d,
        cam_matrix,
        dist_coeffs,
        rvec=rvec_init,
        tvec=tvec_init,
        useExtrinsicGuess=True,
        flags=cv2.SOLVEPNP_ITERATIVE,
    )
    if not ok or not np.all(np.isfinite(rvec)) or not np.all(np.isfinite(tvec)) or float(tvec[2, 0]) <= 0.0:
        return {
            'pose_ok': False,
            'yaw_deg': round(yaw_proxy, 2),
            'pitch_deg': 0.0,
            'roll_deg': 0.0,
            'yaw_proxy_deg': round(yaw_proxy, 2),
        }

    R, _ = cv2.Rodrigues(rvec)
    sy = math.sqrt(float(R[0, 0]) * float(R[0, 0]) + float(R[1, 0]) * float(R[1, 0]))
    if sy > 1e-6:
        raw_rx = math.degrees(math.atan2(float(R[2, 1]), float(R[2, 2])))
        raw_ry = math.degrees(math.atan2(-float(R[2, 0]), sy))
        raw_rz = math.degrees(math.atan2(float(R[1, 0]), float(R[0, 0])))
    else:
        raw_rx = math.degrees(math.atan2(-float(R[1, 2]), float(R[1, 1])))
        raw_ry = math.degrees(math.atan2(-float(R[2, 0]), sy))
        raw_rz = 0.0

    # Degenerate PnP flips often have R[2, 2] near <= 0 or huge pitch wraps
    pose_ok = float(R[2, 2]) > 0.15 and abs(raw_rx) <= 85.0
    pitch_deg = _wrap_90(-raw_rx)
    yaw_deg = _wrap_90(-raw_ry)
    roll_deg = _wrap_90(raw_rz)
    if not pose_ok:
        yaw_deg = yaw_proxy
        pitch_deg = 0.0

    return {
        'pose_ok': bool(pose_ok),
        'yaw_deg': round(float(yaw_deg), 2),
        'pitch_deg': round(float(pitch_deg), 2),
        'roll_deg': round(float(roll_deg), 2),
        'yaw_proxy_deg': round(yaw_proxy, 2),
    }


def extract_face_metrics(
    face_box: list[float],
    lmk106: np.ndarray,
    img_w: int,
    img_h: int,
    conf: float = 1.0,
) -> dict:
    """Compute EAR, MAR, and 3D head pose metrics from 106 landmarks."""
    pts = np.asarray(lmk106, dtype=np.float32)
    ear_left = compute_ear(pts[list(EYE_LEFT_6)])
    ear_right = compute_ear(pts[list(EYE_RIGHT_6)])
    ear = 0.5 * (ear_left + ear_right)
    mar = compute_mar(pts)
    pose = estimate_head_pose(pts, img_w=img_w, img_h=img_h)
    return {
        'face_box': [float(v) for v in face_box],
        'confidence': float(conf),
        'ear_left': round(float(ear_left), 4),
        'ear_right': round(float(ear_right), 4),
        'ear': round(float(ear), 4),
        'mar': round(float(mar), 4),
        'yaw_deg': pose['yaw_deg'],
        'pitch_deg': pose['pitch_deg'],
        'roll_deg': pose['roll_deg'],
        'yaw_proxy_deg': pose['yaw_proxy_deg'],
        'pose_ok': pose['pose_ok'],
        'lmk106': pts,
    }


def face_overlay(metrics: dict | None) -> dict | None:
    """Serialize lightweight face contours and metrics for web/board canvas overlays."""
    if metrics is None:
        return None
    pts = metrics.get('lmk106')
    if pts is None:
        return None
    pts_arr = np.asarray(pts, dtype=np.float32)

    def _poly(idxs: tuple[int, ...]) -> list[list[float]]:
        return [[round(float(pts_arr[i, 0]), 1), round(float(pts_arr[i, 1]), 1)] for i in idxs]

    return {
        'face_box': [round(float(v), 1) for v in metrics['face_box']],
        'confidence': round(float(metrics.get('confidence', 1.0)), 3),
        'left_eye': _poly(EYE_LEFT_POLY),
        'right_eye': _poly(EYE_RIGHT_POLY),
        'mouth_outer': _poly(MOUTH_OUTER_POLY),
        'mouth_inner': _poly(MOUTH_INNER_POLY),
        'nose_tip': [round(float(pts_arr[NOSE_TIP_IDX, 0]), 1), round(float(pts_arr[NOSE_TIP_IDX, 1]), 1)],
        'ear': round(float(metrics['ear']), 3),
        'mar': round(float(metrics['mar']), 3),
        'yaw_deg': round(float(metrics['yaw_deg']), 1),
        'pitch_deg': round(float(metrics['pitch_deg']), 1),
    }


def public_face_metrics(metrics: dict | None) -> dict | None:
    """Return JSON-serializable scalar face metrics without the raw (106, 2) array."""
    if metrics is None:
        return None
    return {k: v for k, v in metrics.items() if k != 'lmk106'}


class DriverBaselineCalibrator:
    """Collect neutral frontal frames during startup to adapt per-driver EAR/MAR/Yaw/Pitch."""

    def __init__(
        self,
        warmup_s: float = 3.0,
        min_samples: int = 12,
        max_samples: int = 45,
        default_ear: float = 0.25,
        default_mar: float = 0.12,
        default_yaw: float = 0.0,
        default_pitch: float = 0.0,
    ) -> None:
        if warmup_s < 0.0:
            raise ValueError(f'warmup_s must be >= 0, got {warmup_s}')
        if min_samples < 1:
            raise ValueError(f'min_samples must be >= 1, got {min_samples}')
        self.warmup_s = float(warmup_s)
        self.min_samples = int(min_samples)
        self.max_samples = max(int(min_samples), int(max_samples))
        self.default_ear = float(default_ear)
        self.default_mar = float(default_mar)
        self.default_yaw = float(default_yaw)
        self.default_pitch = float(default_pitch)
        self.reset()

    def reset(self) -> None:
        """Clear calibration samples and restore fallback priors."""
        self._start_ts: float | None = None
        self._calibrated = False
        self._ears: list[float] = []
        self._mars: list[float] = []
        self._yaws: list[float] = []
        self._pitches: list[float] = []
        self.ear_0 = self.default_ear
        self.mar_0 = self.default_mar
        self.yaw_0 = self.default_yaw
        self.pitch_0 = self.default_pitch

    def _lock(self) -> None:
        self.ear_0 = max(0.13, float(np.median(self._ears)))
        self.mar_0 = min(0.30, float(np.median(self._mars)))
        self.yaw_0 = float(np.median(self._yaws))
        self.pitch_0 = float(np.median(self._pitches))
        self._calibrated = True

    def update(self, metrics: dict | None, now: float) -> dict:
        """Feed one frame's face metrics at timestamp `now` (seconds) and return calibration status."""
        if self._start_ts is None:
            self._start_ts = float(now)
        elapsed = max(0.0, float(now) - self._start_ts)

        if not self._calibrated and metrics is not None:
            ear = float(metrics.get('ear', 0.0))
            mar = float(metrics.get('mar', 1.0))
            yaw = float(metrics.get('yaw_deg', 0.0))
            pitch = float(metrics.get('pitch_deg', 0.0))
            pose_ok = bool(metrics.get('pose_ok', True))
            if pose_ok and ear >= 0.12 and mar <= 0.35 and abs(yaw) <= 60.0 and abs(pitch) <= 35.0:
                self._ears.append(ear)
                self._mars.append(mar)
                self._yaws.append(yaw)
                self._pitches.append(pitch)

            n = len(self._ears)
            if (elapsed >= self.warmup_s and n >= self.min_samples) or n >= self.max_samples:
                self._lock()

        if self._calibrated:
            progress = 1.0
        else:
            time_prog = min(1.0, elapsed / self.warmup_s) if self.warmup_s > 0.0 else 1.0
            sample_prog = min(1.0, len(self._ears) / float(self.min_samples))
            progress = min(time_prog, sample_prog)

        return {
            'calibrated': self._calibrated,
            'progress': round(float(progress), 3),
            'samples': len(self._ears),
            'ear_0': round(self.ear_0, 4),
            'mar_0': round(self.mar_0, 4),
            'yaw_0': round(self.yaw_0, 2),
            'pitch_0': round(self.pitch_0, 2),
        }
