#!/usr/bin/env python3
"""Local-only YOLO phone detection demo; supports Scenario C (phone_v1 + on-demand pose) and e2e (e78)."""
import argparse
import json
import math
import os
import secrets
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

import cv2
import numpy as np
import onnxruntime as ort
import torch
from ultralytics import YOLO

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from core import config as current_config  # noqa: E402  config/current.yaml 决定默认权重、阈值与尺寸
from core.face_metrics import extract_face_metrics, face_overlay, public_face_metrics  # noqa: E402
from core.labels import NAMES, PHONE_NAMES  # noqa: E402
from core.scenario_c import classify_phones_with_pose, extract_primary_person, person_overlay  # noqa: E402
from deploy_rknn.face_postprocess import (  # noqa: E402
    decode_landmark106_outputs,
    decode_retinaface_outputs,
    face_box_from_landmarks,
    pick_primary_face,
    prepare_landmark_crop,
    prepare_landmark_onnx,
    prepare_retinaface_onnx,
)
from deploy_rknn.temporal import DmsTemporalTracker  # noqa: E402


class Handler(BaseHTTPRequestHandler):
    def respond(self, code, content, content_type='application/json; charset=utf-8'):
        if isinstance(content, dict):
            content = json.dumps(content, ensure_ascii=False).encode()
        self.send_response(code)
        self.send_header('Content-Type', content_type)
        self.send_header('Content-Length', str(len(content)))
        self.send_header('Cache-Control', 'no-store')
        self.send_header('X-Content-Type-Options', 'nosniff')
        self.end_headers()
        try:
            self.wfile.write(content)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def local_request(self):
        allowed = {f'127.0.0.1:{self.server.server_port}', f'localhost:{self.server.server_port}'}
        host = self.headers.get('Host', '')
        origin = self.headers.get('Origin')
        return host in allowed and (origin is None or origin in {f'http://{h}' for h in allowed})

    def do_GET(self):
        if not self.local_request():
            return self.respond(403, {'error': '仅支持本机访问'})
        route = urlsplit(self.path).path
        if route in ('/', '/index.html'):
            return self.respond(200, (HERE / 'index.html').read_bytes(), 'text/html; charset=utf-8')
        if route == '/health':
            default_info = self.server.engines[self.server.default_engine]
            fd = getattr(self.server, 'face_dms', None)
            return self.respond(200, {
                'ready': True,
                'pid': os.getpid(),
                'model': default_info['model'],
                'classes': NAMES,
                'default_confidence': default_info['default_confidence'],
                'imgsz': self.server.imgsz,
                'weights_sha256': default_info['weights_sha256'],
                'pose_weights_sha256': default_info.get('pose_weights_sha256'),
                'face_dms_ready': fd is not None,
                'face_det_sha256': fd['det_sha256'] if fd else None,
                'face_lmk_sha256': fd['lmk_sha256'] if fd else None,
                'face_conf': fd['conf'] if fd else None,
                'face_interval': fd['interval'] if fd else None,
                'device': self.server.device,
                'nms_iou': self.server.nms_iou,
                'default_engine': self.server.default_engine,
                'engines': self.server.public_engines,
            })
        if route == '/favicon.ico':
            return self.respond(204, b'', 'image/x-icon')
        self.respond(404, {'error': '页面不存在'})

    def do_POST(self):
        if not self.local_request():
            return self.respond(403, {'error': '仅支持本机访问'})
        url = urlsplit(self.path)
        if url.path == '/api/shutdown':
            if self.headers.get('X-Demo-Token') != self.server.shutdown_token:
                return self.respond(403, {'error': '无效的停止请求'})
            self.respond(200, {'stopped': True})
            threading.Thread(target=self.server.shutdown, daemon=True).start()
            return
        if url.path == '/api/dms/recalibrate':
            fd = getattr(self.server, 'face_dms', None)
            if fd is None:
                return self.respond(400, {'error': '人脸 DMS 未启用'})
            with self.server.inference_lock:
                fd['tracker'].recalibrate()
                fd['cached_face_box'] = None
                fd['cached_face_conf'] = 0.0
                fd['cached_shape'] = None
                fd['age'] = 0
            return self.respond(200, {'ok': True, 'recalibrated': True})
        if url.path == '/api/dms/reset':
            fd = getattr(self.server, 'face_dms', None)
            if fd is None:
                return self.respond(400, {'error': '人脸 DMS 未启用'})
            with self.server.inference_lock:
                fd['tracker'].reset()
                fd['cached_face_box'] = None
                fd['cached_face_conf'] = 0.0
                fd['cached_shape'] = None
                fd['age'] = 0
            return self.respond(200, {'ok': True, 'reset': True})
        if url.path != '/api/predict':
            return self.respond(404, {'error': '接口不存在'})
        try:
            query = parse_qs(url.query)
            engine = query.get('engine', [self.server.default_engine])[0]
            if engine not in self.server.engines:
                return self.respond(400, {'error': f'不支持的检测引擎: {engine}'})
            engine_info = self.server.engines[engine]
            confidence = float(query.get('confidence', [engine_info['default_confidence']])[0])
            require_wrist = query.get('require_wrist', ['0'])[0].lower() in ('1', 'true', 'yes')
            fd = getattr(self.server, 'face_dms', None)
            use_face_dms = (
                fd is not None
                and query.get('face_dms', ['1'])[0].lower() in ('1', 'true', 'yes')
            )
            is_stream = query.get('stream', ['0'])[0].lower() in ('1', 'true', 'yes')
            length = int(self.headers.get('Content-Length', '0'))
            if not math.isfinite(confidence) or not 0.1 <= confidence <= 0.95:
                return self.respond(400, {'error': '阈值须在 0.1 到 0.95 之间'})
            if not 0 < length <= 16 * 1024 * 1024:
                return self.respond(413, {'error': '图片过大，请缩小图片后重试'})
            payload = self.rfile.read(length)
            decode_started = time.perf_counter()
            frame = cv2.imdecode(np.frombuffer(payload, dtype=np.uint8), cv2.IMREAD_COLOR)
            if frame is None:
                return self.respond(400, {'error': '无法读取图片，请选择有效的图片文件'})
            height, width = frame.shape[:2]
            if width * height > 20_000_000:
                return self.respond(413, {'error': '图片分辨率过高'})
            decode_ms = (time.perf_counter() - decode_started) * 1000
            started = time.perf_counter()
            with self.server.inference_lock:
                if engine == 'e2e':
                    result = engine_info['instance'].predict(
                        frame,
                        imgsz=self.server.imgsz,
                        conf=confidence,
                        iou=self.server.nms_iou,
                        device=self.server.device,
                        verbose=False,
                    )[0]
                    detections = [
                        {
                            'class_id': int(cls),
                            'label': engine_info['instance'].names[int(cls)],
                            'confidence': float(score),
                            'xyxy': box,
                        }
                        for box, score, cls in zip(
                            result.boxes.xyxy.cpu().tolist(),
                            result.boxes.conf.cpu().tolist(),
                            result.boxes.cls.cpu().tolist(),
                        )
                    ]
                    response = {
                        'width': width,
                        'height': height,
                        'engine': 'e2e',
                        'detections': detections,
                        'pose_triggered': False,
                        'pose_overlay': None,
                        'inference_ms': round(result.speed['inference'], 1),
                        'processing_ms': round((time.perf_counter() - started) * 1000, 1),
                        'decode_ms': round(decode_ms, 1),
                        'preprocess_ms': round(result.speed['preprocess'], 1),
                        'postprocess_ms': round(result.speed['postprocess'], 1),
                    }
                else:
                    phone_res = engine_info['phone_model'].predict(
                        frame,
                        imgsz=self.server.imgsz,
                        conf=confidence,
                        iou=self.server.nms_iou,
                        classes=[0],
                        device=self.server.device,
                        verbose=False,
                    )[0]
                    phone_boxes = [
                        {'confidence': float(score), 'xyxy': box}
                        for box, score in zip(
                            phone_res.boxes.xyxy.cpu().tolist(),
                            phone_res.boxes.conf.cpu().tolist(),
                        )
                    ]
                    pose_triggered = bool(phone_boxes)
                    person = None
                    pose_inf = pose_pre = pose_post = 0.0
                    if pose_triggered:
                        pose_res = engine_info['pose_model'].predict(
                            frame,
                            imgsz=self.server.imgsz,
                            conf=0.25,
                            iou=self.server.nms_iou,
                            device=self.server.device,
                            verbose=False,
                        )[0]
                        person = extract_primary_person(pose_res)
                        pose_inf = float(pose_res.speed['inference'])
                        pose_pre = float(pose_res.speed['preprocess'])
                        pose_post = float(pose_res.speed['postprocess'])
                    c_out = classify_phones_with_pose(
                        phone_boxes,
                        person,
                        conf_thr=confidence,
                        require_wrist=require_wrist,
                    )
                    detections = [
                        {
                            'class_id': int(d['class_id']),
                            'label': d['class_name'],
                            'confidence': float(d['confidence']),
                            'xyxy': d['xyxy'],
                            'reason': d['reason'],
                            'near_wrist': bool(d['near_wrist']),
                        }
                        for d in c_out['detections']
                    ]

                    face_det_ms = 0.0
                    face_lmk_ms = 0.0
                    face_metrics = None
                    dms_state = None
                    if use_face_dms and fd is not None:
                        frame_shape = (height, width)
                        use_cache = (
                            is_stream
                            and fd['interval'] > 1
                            and fd['cached_face_box'] is not None
                            and fd['cached_shape'] == frame_shape
                            and fd['age'] < fd['interval']
                        )
                        face_box = None
                        face_conf = 0.0
                        if use_cache:
                            face_box = fd['cached_face_box']
                            face_conf = fd['cached_face_conf']
                            fd['age'] += 1
                        else:
                            t_fd0 = time.perf_counter()
                            rf_tensor, rf_meta = prepare_retinaface_onnx(frame)
                            rf_outs = fd['det_sess'].run(None, {fd['det_in']: rf_tensor})
                            faces = decode_retinaface_outputs(rf_outs, rf_meta, conf_thr=fd['conf'], nms_iou=0.40)
                            face = pick_primary_face(faces, prefer_box=fd['cached_face_box'] if is_stream else None)
                            face_det_ms = (time.perf_counter() - t_fd0) * 1000.0
                            if face is not None:
                                face_box = face['xyxy']
                                face_conf = float(face['confidence'])
                                if is_stream:
                                    fd['cached_face_box'] = face_box
                                    fd['cached_face_conf'] = face_conf
                                    fd['cached_shape'] = frame_shape
                                    fd['age'] = 1
                            elif is_stream:
                                fd['cached_face_box'] = None
                                fd['cached_face_conf'] = 0.0
                                fd['cached_shape'] = None
                                fd['age'] = 0

                        if face_box is not None:
                            t_fl0 = time.perf_counter()
                            crop_bgr, _, IM = prepare_landmark_crop(frame, face_box)
                            lmk_tensor = prepare_landmark_onnx(crop_bgr)
                            lmk_outs = fd['lmk_sess'].run(None, {fd['lmk_in']: lmk_tensor})
                            lmk106 = decode_landmark106_outputs(lmk_outs, IM)
                            face_metrics = extract_face_metrics(
                                face_box, lmk106, img_w=width, img_h=height, conf=face_conf
                            )
                            face_lmk_ms = (time.perf_counter() - t_fl0) * 1000.0
                            if is_stream:
                                if face_metrics['pose_ok']:
                                    fd['cached_face_box'] = face_box_from_landmarks(lmk106, width, height)
                                else:
                                    fd['cached_face_box'] = None
                                    fd['cached_face_conf'] = 0.0
                                    fd['cached_shape'] = None
                                    fd['age'] = 0

                        if is_stream:
                            dms_state = fd['tracker'].update(
                                c_out['detections'],
                                face_metrics=face_metrics,
                                person_detected=c_out['person_detected'],
                            )

                    face_ms = face_det_ms + face_lmk_ms
                    phone_inf = float(phone_res.speed['inference'])
                    phone_pre = float(phone_res.speed['preprocess'])
                    phone_post = float(phone_res.speed['postprocess'])
                    response = {
                        'width': width,
                        'height': height,
                        'engine': 'scenario_c',
                        'detections': detections,
                        'raw_phone_count': c_out['raw_phone_count'],
                        'pose_triggered': pose_triggered,
                        'phone_ms': round(phone_inf, 1),
                        'pose_ms': round(pose_inf, 1),
                        'face_ms': round(face_ms, 1),
                        'face_det_ms': round(face_det_ms, 1),
                        'face_lmk_ms': round(face_lmk_ms, 1),
                        'face_detected': face_metrics is not None,
                        'face_metrics': public_face_metrics(face_metrics),
                        'face_overlay': face_overlay(face_metrics),
                        'dms': dms_state,
                        'pose_overlay': person_overlay(person),
                        'inference_ms': round(phone_inf + pose_inf + face_ms, 1),
                        'processing_ms': round((time.perf_counter() - started) * 1000, 1),
                        'decode_ms': round(decode_ms, 1),
                        'preprocess_ms': round(phone_pre + pose_pre, 1),
                        'postprocess_ms': round(phone_post + pose_post, 1),
                    }
            self.respond(200, response)
        except (ValueError, OSError):
            self.respond(400, {'error': '无法读取图片或请求参数'})
        except Exception as error:
            print(f'Inference error: {error!r}', flush=True)
            self.respond(500, {'error': '检测失败，请重试'})

    def log_message(self, format, *args):
        # Avoid logging every webcam frame; retain failures and startup messages.
        if len(args) > 1 and str(args[1]) not in ('200', '204'):
            super().log_message(format, *args)


def _public_engines(engines):
    hidden = {'instance', 'phone_model', 'pose_model', 'weights', 'pose_weights'}
    return {
        name: {k: v for k, v in info.items() if k not in hidden}
        for name, info in engines.items()
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--weights', type=Path, help='临时覆盖 config/current.yaml 中的端到端权重（不做哈希比对）')
    parser.add_argument('--port', type=int, default=8765)
    args = parser.parse_args()

    imgsz = current_config.imgsz()
    device = 'mps' if torch.backends.mps.is_available() else 'cpu'
    dummy = np.zeros((480, 640, 3), dtype=np.uint8)

    try:
        if args.weights:
            weights = args.weights.resolve()
            if not weights.is_file():
                raise FileNotFoundError(f'权重不存在: {weights}')
            e2e_model = YOLO(str(weights))
            if e2e_model.names != NAMES:
                raise SystemExit('模型类别映射错误')
            e2e_model.predict(dummy, imgsz=imgsz, device=device, verbose=False)
            engines = {
                'e2e': {
                    'label': '端到端 · 临时权重',
                    'model': 'YOLO11n (e2e)',
                    'default_confidence': current_config.confidence(),
                    'weights': str(weights),
                    'weights_sha256': current_config.sha256(weights),
                    'supports_require_wrist': False,
                    'instance': e2e_model,
                }
            }
            default_engine = 'e2e'
        else:
            e2e_weights = current_config.weights_path(verify=True)
            e2e_model = YOLO(str(e2e_weights))
            if e2e_model.names != NAMES:
                raise SystemExit('模型类别映射错误')
            e2e_model.predict(dummy, imgsz=imgsz, device=device, verbose=False)
            engines = {
                'e2e': {
                    'label': '端到端 · e78',
                    'model': 'YOLO11n (e2e)',
                    'default_confidence': current_config.confidence(),
                    'weights': str(e2e_weights),
                    'weights_sha256': current_config.sha256(e2e_weights),
                    'supports_require_wrist': False,
                    'instance': e2e_model,
                }
            }
            if current_config.scenario_c() is not None:
                phone_weights = current_config.scenario_c_phone_weights(verify=True)
                phone_model = YOLO(str(phone_weights))
                if phone_model.names != PHONE_NAMES:
                    raise SystemExit('场景 C 手机检测模型类别映射错误')
                pose_weights = current_config.scenario_c_pose_weights(verify=True)
                pose_model = YOLO(str(pose_weights))
                if pose_model.names != {0: 'person'} or getattr(pose_model, 'task', None) != 'pose':
                    raise SystemExit('场景 C 姿态模型类别或任务映射错误')
                phone_model.predict(dummy, imgsz=imgsz, classes=[0], device=device, verbose=False)
                pose_model.predict(dummy, imgsz=imgsz, device=device, verbose=False)
                engines['scenario_c'] = {
                    'label': '场景 C · phone_v1',
                    'model': 'YOLO11n phone_v1 + pose',
                    'default_confidence': current_config.scenario_c_confidence(),
                    'weights': str(phone_weights),
                    'weights_sha256': current_config.sha256(phone_weights),
                    'pose_weights': str(pose_weights),
                    'pose_weights_sha256': current_config.sha256(pose_weights),
                    'supports_require_wrist': True,
                    'phone_model': phone_model,
                    'pose_model': pose_model,
                }
            default_engine = current_config.default_engine()
            if default_engine not in engines:
                default_engine = 'e2e'
    except (FileNotFoundError, ValueError) as error:
        raise SystemExit(str(error))

    try:
        server = ThreadingHTTPServer(('127.0.0.1', args.port), Handler)
    except OSError as error:
        if error.errno not in (48, 98):
            raise
        server = ThreadingHTTPServer(('127.0.0.1', 0), Handler)

    face_dms = None
    if not args.weights and current_config.face_dms_enabled():
        det_path = current_config.face_dms_det_onnx(verify=True)
        lmk_path = current_config.face_dms_lmk_onnx(verify=True)
        det_sess = ort.InferenceSession(str(det_path), providers=['CPUExecutionProvider'])
        lmk_sess = ort.InferenceSession(str(lmk_path), providers=['CPUExecutionProvider'])
        det_in = det_sess.get_inputs()[0].name
        lmk_in = lmk_sess.get_inputs()[0].name
        rf_t, _ = prepare_retinaface_onnx(dummy)
        det_sess.run(None, {det_in: rf_t})
        crop_dummy, _, _ = prepare_landmark_crop(dummy, [200.0, 100.0, 400.0, 340.0])
        lmk_sess.run(None, {lmk_in: prepare_landmark_onnx(crop_dummy)})
        face_dms = {
            'det_sess': det_sess,
            'lmk_sess': lmk_sess,
            'det_in': det_in,
            'lmk_in': lmk_in,
            'det_sha256': current_config.sha256(det_path),
            'lmk_sha256': current_config.sha256(lmk_path),
            'conf': current_config.face_dms_conf(),
            'interval': current_config.face_dms_interval(),
            'tracker': DmsTemporalTracker(),
            'cached_face_box': None,
            'cached_face_conf': 0.0,
            'cached_shape': None,
            'age': 0,
        }

    default_info = engines[default_engine]
    server.daemon_threads = True
    server.engines = engines
    server.public_engines = _public_engines(engines)
    server.default_engine = default_engine
    server.face_dms = face_dms
    server.device = device
    server.inference_lock = threading.Lock()
    server.shutdown_token = secrets.token_urlsafe(24)
    server.imgsz = imgsz
    server.nms_iou = current_config.nms_iou()
    server.confidence = default_info['default_confidence']
    server.weights_sha256 = default_info['weights_sha256']

    runtime = {
        'pid': os.getpid(),
        'url': f'http://127.0.0.1:{server.server_port}',
        'default_engine': default_engine,
        'weights': default_info['weights'],
        'weights_sha256': default_info['weights_sha256'],
        'default_confidence': default_info['default_confidence'],
        'engines': server.public_engines,
        'shutdown_token': server.shutdown_token,
        'device': device,
    }
    runtime_file = HERE / 'runtime.json'
    temporary = HERE / 'runtime.json.tmp'
    temporary.write_text(json.dumps(runtime, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    temporary.replace(runtime_file)
    print(f'READY {runtime["url"]} | device={device} | default_engine={default_engine} | weights={default_info["weights"]}', flush=True)
    try:
        server.serve_forever()
    finally:
        server.server_close()


if __name__ == '__main__':
    main()
