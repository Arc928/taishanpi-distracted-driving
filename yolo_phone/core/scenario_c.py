"""Scenario C geometry engine: single-class phone detection + driver pose rules."""
from __future__ import annotations

import math

CELL_PHONE_COCO_ID = 67
KP_HEAD = (0, 1, 2, 3, 4)      # nose, l_eye, r_eye, l_ear, r_ear
KP_SHOULDERS = (5, 6)
KP_WRISTS = (9, 10)


def point_to_box_dist(px: float, py: float, box: list[float]) -> float:
    """Euclidean distance from point (px, py) to axis-aligned box [x1, y1, x2, y2]."""
    x1, y1, x2, y2 = box
    dx = max(x1 - px, 0.0, px - x2)
    dy = max(y1 - py, 0.0, py - y2)
    return math.hypot(dx, dy)


def boxes_overlap(a: list[float], b: list[float]) -> bool:
    """Return True if axis-aligned boxes [x1, y1, x2, y2] overlap or touch."""
    return not (a[2] < b[0] or b[2] < a[0] or a[3] < b[1] or b[3] < a[1])


def _point_in_box(pt: tuple[float, float, float], box: list[float]) -> bool:
    return box[0] <= pt[0] <= box[2] and box[1] <= pt[1] <= box[3]


def expand_box(box: list[float], margin: float) -> list[float]:
    """Expand [x1, y1, x2, y2] equally on all sides by margin pixels."""
    return [box[0] - margin, box[1] - margin, box[2] + margin, box[3] + margin]


def phone_class_id(model) -> int:
    """Resolve the phone class id for either single-class {0: 'phone'} or COCO {67: 'cell phone'}."""
    names = model.names
    if names == {0: 'phone'}:
        return 0
    if names.get(CELL_PHONE_COCO_ID) == 'cell phone':
        return CELL_PHONE_COCO_ID
    raise ValueError(f'Unsupported phone model class mapping: {names}')


def extract_primary_person_from_arrays(
    xyxys,
    confs,
    kps_xy=None,
    kps_conf=None,
    min_person_conf: float = 0.25,
) -> dict | None:
    """Pick the largest detected person (driver heuristic) from plain arrays/lists and derive head geometry."""
    if xyxys is None or confs is None or len(xyxys) == 0 or len(confs) == 0:
        return None
    kps_xy = [] if kps_xy is None else kps_xy
    kps_conf = [] if kps_conf is None else kps_conf
    best_idx = None
    best_area = -1.0
    for i, (b, c) in enumerate(zip(xyxys, confs)):
        if float(c) < min_person_conf:
            continue
        area = max(0.0, float(b[2]) - float(b[0])) * max(0.0, float(b[3]) - float(b[1]))
        if area > best_area:
            best_area = area
            best_idx = i
    if best_idx is None:
        return None

    raw_box = xyxys[best_idx]
    box = raw_box if isinstance(raw_box, list) else [float(v) for v in raw_box]
    bw = max(1.0, float(box[2]) - float(box[0]))
    bh = max(1.0, float(box[3]) - float(box[1]))
    kxy = kps_xy[best_idx] if best_idx < len(kps_xy) else []
    kc = kps_conf[best_idx] if best_idx < len(kps_conf) else []

    def valid_kp(idx: int, min_c: float = 0.30):
        if idx < len(kxy) and idx < len(kc) and float(kc[idx]) >= min_c:
            x, y = kxy[idx]
            if float(x) > 0 or float(y) > 0:
                return (float(x), float(y), float(kc[idx]))
        return None

    head_pts = {i: pt for i in KP_HEAD if (pt := valid_kp(i)) is not None}
    wrist_pts = {i: pt for i in KP_WRISTS if (pt := valid_kp(i)) is not None}
    l_sh, r_sh = valid_kp(5), valid_kp(6)

    candidates = [0.22 * min(bw, bh), 20.0]
    if 3 in head_pts and 4 in head_pts:
        candidates.append(math.hypot(head_pts[3][0] - head_pts[4][0], head_pts[3][1] - head_pts[4][1]))
    if 1 in head_pts and 2 in head_pts:
        candidates.append(1.8 * math.hypot(head_pts[1][0] - head_pts[2][0], head_pts[1][1] - head_pts[2][1]))
    if l_sh and r_sh:
        candidates.append(0.42 * math.hypot(l_sh[0] - r_sh[0], l_sh[1] - r_sh[1]))
    head_scale = max(candidates)

    if head_pts:
        xs = [p[0] for p in head_pts.values()]
        ys = [p[1] for p in head_pts.values()]
        x_span = max(xs) - min(xs)
        pad_side = max(0.20 * head_scale, 0.5 * max(0.0, 1.10 * head_scale - x_span))
        head_box = [
            min(xs) - pad_side,
            min(ys) - 0.45 * head_scale,
            max(xs) + pad_side,
            max(ys) + 0.45 * head_scale,
        ]
        head_max_y = max(ys)
    else:
        hx = 0.5 * (float(box[0]) + float(box[2]))
        head_box = [
            hx - 0.60 * head_scale,
            float(box[1]),
            hx + 0.60 * head_scale,
            float(box[1]) + 1.25 * head_scale,
        ]
        head_max_y = float(box[1]) + 0.25 * bh

    return {
        'box': box,
        'conf': float(confs[best_idx]),
        'head_scale': float(head_scale),
        'head_box': head_box,
        'head_max_y': float(head_max_y),
        'head_pts': head_pts,
        'wrist_pts': wrist_pts,
    }


def extract_primary_person(pose_result) -> dict | None:
    """Pick the largest detected person (driver heuristic) and derive head geometry."""
    if pose_result.boxes is None or len(pose_result.boxes) == 0:
        return None
    xyxys = pose_result.boxes.xyxy.cpu().tolist()
    confs = pose_result.boxes.conf.cpu().tolist()
    kps_xy = pose_result.keypoints.xy.cpu().tolist() if pose_result.keypoints is not None else []
    kps_conf = (
        pose_result.keypoints.conf.cpu().tolist()
        if (pose_result.keypoints is not None and pose_result.keypoints.conf is not None)
        else []
    )
    return extract_primary_person_from_arrays(xyxys, confs, kps_xy, kps_conf)


def classify_phones_with_pose(
    phone_boxes: list[dict],
    person: dict | None,
    conf_thr: float,
    require_wrist: bool = False,
) -> dict:
    """Apply fixed a-priori geometry rules to convert generic phone boxes into texting/calling."""
    vis_phones = [b for b in phone_boxes if b['confidence'] >= conf_thr]
    if not vis_phones:
        return {
            'raw_phone_count': 0,
            'driver_phone_count': 0,
            'detections': [],
            'person_detected': person is not None,
        }

    detections = []
    for ph in vis_phones:
        pbox = ph['xyxy']
        pcx = 0.5 * (pbox[0] + pbox[2])
        pcy = 0.5 * (pbox[1] + pbox[3])

        if person is None:
            if require_wrist:
                continue
            detections.append({
                'class_id': 0,
                'class_name': 'texting',
                'confidence': ph['confidence'],
                'xyxy': pbox,
                'reason': 'no_person_fallback_texting',
                'near_wrist': False,
            })
            continue

        s_h = person['head_scale']
        in_driver_box = boxes_overlap(pbox, expand_box(person['box'], 0.35 * s_h))
        head_dists = [point_to_box_dist(pt[0], pt[1], pbox) for pt in person['head_pts'].values()]
        wrist_dists = [point_to_box_dist(pt[0], pt[1], pbox) for pt in person['wrist_pts'].values()]
        min_head_dist = min(head_dists) if head_dists else float('inf')
        min_wrist_dist = min(wrist_dists) if wrist_dists else float('inf')
        near_wrist = min_wrist_dist <= 1.5 * s_h

        # Association to primary driver
        belongs = in_driver_box or min_head_dist <= 1.5 * s_h or near_wrist
        if not belongs:
            continue
        if require_wrist and person['wrist_pts'] and not near_wrist and not boxes_overlap(pbox, person['head_box']):
            continue

        # Calling vs texting geometry rule
        ph_h = max(0.0, pbox[3] - pbox[1])
        ptop_y = pbox[1] + 0.25 * ph_h
        head_ctr_dists = [math.hypot(pcx - pt[0], pcy - pt[1]) for pt in person['head_pts'].values()]
        min_head_ctr_dist = min(head_ctr_dists) if head_ctr_dists else float('inf')

        oversized_front = (ph_h > 1.45 * s_h) and (min_head_ctr_dist > 0.70 * s_h)
        hp = person['head_pts']
        has_both_eyes = (1 in hp and 2 in hp and abs(hp[1][0] - hp[2][0]) >= 0.35 * s_h)
        has_both_ears = (3 in hp and 4 in hp and abs(hp[3][0] - hp[4][0]) >= 0.65 * s_h)
        blocks_front_face = False
        if has_both_eyes or has_both_ears:
            mid_x = 0.5 * (hp[1][0] + hp[2][0]) if has_both_eyes else 0.5 * (hp[3][0] + hp[4][0])
            lat_offset = abs(pcx - mid_x) / s_h
            ear_dists = [point_to_box_dist(hp[k][0], hp[k][1], pbox) for k in (3, 4) if k in hp]
            min_ear_dist = min(ear_dists) if ear_dists else float('inf')
            covers_nose = (0 in hp) and _point_in_box(hp[0], pbox)
            covers_eyes = [k for k in (1, 2) if k in hp and _point_in_box(hp[k], pbox)]
            blocks_eye_nose = (
                covers_nose
                or len(covers_eyes) == 2
                or (len(covers_eyes) == 1 and min_ear_dist > 0.15 * s_h and lat_offset < 0.45)
            )
            centered_on_face = has_both_ears and (lat_offset <= 0.20) and (min_ear_dist > 0.15 * s_h)
            blocks_front_face = blocks_eye_nose or centered_on_face

        if oversized_front:
            cls_id, cls_name, reason = 0, 'texting', 'oversized_close_to_camera'
        elif blocks_front_face:
            cls_id, cls_name, reason = 0, 'texting', 'blocking_front_face'
        else:
            head_box = person['head_box']
            ctr_in_head = (head_box[0] <= pcx <= head_box[2]) and (head_box[1] <= pcy <= head_box[3])
            top_in_head = (head_box[0] <= pcx <= head_box[2]) and (head_box[1] <= ptop_y <= head_box[3])
            if hp:
                near_head_level = (
                    (min_head_dist <= 0.40 * s_h)
                    and (min_head_ctr_dist <= 0.85 * s_h)
                    and (pcy <= person['head_max_y'] + 0.75 * s_h)
                )
                if ctr_in_head or top_in_head or near_head_level:
                    cls_id, cls_name, reason = 1, 'calling', 'near_head_or_ear'
                else:
                    cls_id, cls_name, reason = 0, 'texting', 'below_head'
            else:
                if boxes_overlap(pbox, head_box) and pcy <= person['head_max_y'] + 0.75 * s_h:
                    cls_id, cls_name, reason = 1, 'calling', 'near_head_box_fallback'
                else:
                    cls_id, cls_name, reason = 0, 'texting', 'below_head'

        detections.append({
            'class_id': cls_id,
            'class_name': cls_name,
            'confidence': ph['confidence'],
            'xyxy': pbox,
            'reason': reason,
            'near_wrist': near_wrist,
            'min_head_dist_norm': round(min_head_dist / s_h, 3) if math.isfinite(min_head_dist) else None,
        })

    return {
        'raw_phone_count': len(vis_phones),
        'driver_phone_count': len(detections),
        'detections': detections,
        'person_detected': person is not None,
    }


def person_overlay(person: dict | None) -> dict | None:
    """Serialize primary-driver head and wrist overlay geometry rounded to 1 decimal."""
    if person is None:
        return None
    return {
        'head_box': [round(float(v), 1) for v in person['head_box']],
        'head_pts': [[round(float(pt[0]), 1), round(float(pt[1]), 1)] for pt in person['head_pts'].values()],
        'wrist_pts': [[round(float(pt[0]), 1), round(float(pt[1]), 1)] for pt in person['wrist_pts'].values()],
    }
