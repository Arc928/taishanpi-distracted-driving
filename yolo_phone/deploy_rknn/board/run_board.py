#!/usr/bin/env python3
"""TaishanPi RK3566 Debian 13 Scenario C live camera / video / image runner with MJPEG web preview."""
from __future__ import annotations

import argparse
import json
import signal
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

import cv2

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

from engine import ScenarioCBoardEngine, draw_overlay  # noqa: E402

IMAGE_EXTS = {'.jpg', '.jpeg', '.png', '.bmp', '.webp'}

DASHBOARD_HTML = """<!doctype html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width,initial-scale=1" />
  <title>泰山派 RK3566 分心驾驶检测 (场景 C)</title>
  <style>
    body { font-family: -apple-system, BlinkMacSystemFont, sans-serif; margin: 16px; background: #11161d; color: #e8eef5; }
    .wrap { max-width: 960px; margin: 0 auto; }
    .card { background: #1a222d; border-radius: 10px; padding: 14px; margin-bottom: 12px; }
    .row { display: flex; flex-wrap: wrap; gap: 14px; align-items: center; }
    img { width: 100%; border-radius: 8px; background: #000; display: block; }
    .badge { padding: 4px 10px; border-radius: 999px; font-weight: 600; font-size: 14px; }
    .safe { background: #1e4620; color: #8be08e; }
    .alert { background: #6b1d1d; color: #ffb3b3; }
    label { font-size: 14px; display: flex; align-items: center; gap: 6px; }
    button { background: #2d4b73; color: #fff; border: 0; padding: 6px 12px; border-radius: 6px; cursor: pointer; }
    pre { margin: 0; font-size: 13px; color: #b7c6d9; white-space: pre-wrap; }
  </style>
</head>
<body>
<div class="wrap">
  <div class="card row" style="justify-content:space-between;">
    <div><strong>泰山派 RK3566 实时监测（场景 C：phone_v1 + 按需 pose）</strong></div>
    <span id="badge" class="badge safe">SAFE</span>
  </div>
  <div class="card"><img src="/stream.mjpg" alt="live stream" /></div>
  <div class="card row">
    <label>阈值 <input id="conf" type="range" min="0.15" max="0.85" step="0.05" value="0.40" /><span id="confv">0.40</span></label>
    <label><input id="wrist" type="checkbox" /> 手持校验（防支架）</label>
    <label><input id="pose" type="checkbox" checked /> 显示姿态辅助线</label>
    <label>姿态间隔 <select id="poseInt"><option value="1">1帧</option><option value="3" selected>3帧</option><option value="5">5帧</option></select></label>
    <button onclick="resetTemporal()">重置状态机</button>
  </div>
  <div class="card"><pre id="meta">连接中...</pre></div>
</div>
<script>
const confEl = document.getElementById('conf');
const confV = document.getElementById('confv');
const wristEl = document.getElementById('wrist');
const poseEl = document.getElementById('pose');
const poseIntEl = document.getElementById('poseInt');

async function pushConfig(extra={}) {
  confV.textContent = Number(confEl.value).toFixed(2);
  await fetch('/api/config', {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({
      conf_thr: Number(confEl.value),
      require_wrist: wristEl.checked,
      show_pose: poseEl.checked,
      pose_interval: Number(poseIntEl.value),
      ...extra
    })
  });
}
function resetTemporal() { pushConfig({reset_temporal: true}); }
confEl.addEventListener('change', () => pushConfig());
wristEl.addEventListener('change', () => pushConfig());
poseEl.addEventListener('change', () => pushConfig());
poseIntEl.addEventListener('change', () => pushConfig());

async function init() {
  const r = await fetch('/health');
  const h = await r.json();
  confEl.value = h.conf_thr;
  confV.textContent = Number(h.conf_thr).toFixed(2);
  wristEl.checked = !!h.require_wrist;
  poseEl.checked = !!h.show_pose;
  if (h.pose_interval !== undefined) {
    const valStr = String(h.pose_interval);
    if (![...poseIntEl.options].some(o => o.value === valStr)) {
      const opt = document.createElement('option');
      opt.value = valStr;
      opt.textContent = valStr + '帧';
      poseIntEl.appendChild(opt);
    }
    poseIntEl.value = valStr;
  }
}
async function poll() {
  try {
    const r = await fetch('/status');
    const s = await r.json();
    const t = s.temporal || {};
    const b = document.getElementById('badge');
    if (t.active) {
      b.className = 'badge alert';
      b.textContent = 'ALERT: ' + (t.label || '').toUpperCase();
    } else {
      b.className = 'badge safe';
      b.textContent = 'SAFE';
    }
    document.getElementById('meta').textContent = JSON.stringify(s, null, 2);
  } catch (e) {}
}
init();
setInterval(poll, 400);
</script>
</body>
</html>
"""


class BoardStreamState:
    def __init__(self, engine: ScenarioCBoardEngine, show_pose: bool = False) -> None:
        self.engine = engine
        self.lock = threading.Lock()
        self.cond = threading.Condition(self.lock)
        self.conf_thr = engine.conf_thr
        self.require_wrist = engine.require_wrist
        self.show_pose = bool(show_pose)
        self.pose_interval = engine.pose_interval
        self.latest_jpeg: bytes | None = None
        self.frame_seq = 0
        self.latest_status: dict = {'ready': True, 'frame_seq': 0}

    def get_params(self) -> tuple[float, bool, bool, int]:
        with self.lock:
            return self.conf_thr, self.require_wrist, self.show_pose, self.pose_interval

    def update_config(self, payload: dict) -> dict:
        with self.lock:
            if 'conf_thr' in payload:
                val = float(payload['conf_thr'])
                if not 0.10 <= val <= 0.95:
                    raise ValueError('conf_thr must be in [0.10, 0.95]')
                self.conf_thr = val
            if 'require_wrist' in payload:
                self.require_wrist = bool(payload['require_wrist'])
            if 'show_pose' in payload:
                self.show_pose = bool(payload['show_pose'])
            if 'pose_interval' in payload:
                pi = int(payload['pose_interval'])
                if not 1 <= pi <= 15:
                    raise ValueError('pose_interval must be in [1, 15]')
                if pi != self.pose_interval:
                    self.pose_interval = pi
                    self.engine.reset_pose_cache()
            if payload.get('reset_temporal'):
                self.engine.tracker.reset()
                self.engine.reset_pose_cache()
            return {
                'conf_thr': self.conf_thr,
                'require_wrist': self.require_wrist,
                'show_pose': self.show_pose,
                'pose_interval': self.pose_interval,
            }

    def publish(self, jpeg_bytes: bytes, status: dict) -> None:
        with self.cond:
            self.latest_jpeg = jpeg_bytes
            self.frame_seq += 1
            status['frame_seq'] = self.frame_seq
            self.latest_status = status
            self.cond.notify_all()


def _make_handler(state: BoardStreamState):
    class Handler(BaseHTTPRequestHandler):
        def _send(self, code: int, body: bytes, content_type: str) -> None:
            self.send_response(code)
            self.send_header('Content-Type', content_type)
            self.send_header('Content-Length', str(len(body)))
            self.send_header('Cache-Control', 'no-store')
            self.end_headers()
            try:
                self.wfile.write(body)
            except (BrokenPipeError, ConnectionResetError):
                pass

        def do_GET(self) -> None:
            path = urlsplit(self.path).path
            if path in ('/', '/index.html'):
                self._send(200, DASHBOARD_HTML.encode('utf-8'), 'text/html; charset=utf-8')
                return
            if path == '/health':
                conf_thr, require_wrist, show_pose, pose_interval = state.get_params()
                data = {
                    'ready': True,
                    'backend': state.engine.backend,
                    'phone_model': state.engine.phone_model_path.name,
                    'pose_model': state.engine.pose_model_path.name,
                    'conf_thr': conf_thr,
                    'require_wrist': require_wrist,
                    'show_pose': show_pose,
                    'pose_interval': pose_interval,
                }
                self._send(200, json.dumps(data, ensure_ascii=False).encode('utf-8'), 'application/json; charset=utf-8')
                return
            if path == '/status':
                with state.lock:
                    data = dict(state.latest_status)
                self._send(200, json.dumps(data, ensure_ascii=False).encode('utf-8'), 'application/json; charset=utf-8')
                return
            if path == '/stream.mjpg':
                self.send_response(200)
                self.send_header('Content-Type', 'multipart/x-mixed-replace; boundary=frame')
                self.send_header('Cache-Control', 'no-store')
                self.end_headers()
                last_seq = -1
                try:
                    while True:
                        with state.cond:
                            if state.frame_seq == last_seq:
                                state.cond.wait(timeout=1.0)
                            if state.latest_jpeg is None or state.frame_seq == last_seq:
                                continue
                            jpg = state.latest_jpeg
                            last_seq = state.frame_seq
                        header = (
                            f'--frame\r\nContent-Type: image/jpeg\r\nContent-Length: {len(jpg)}\r\n\r\n'
                        ).encode('ascii')
                        self.wfile.write(header + jpg + b'\r\n')
                except (BrokenPipeError, ConnectionResetError):
                    return
                return
            self._send(404, b'{"error":"not found"}', 'application/json')

        def do_POST(self) -> None:
            if urlsplit(self.path).path != '/api/config':
                self._send(404, b'{"error":"not found"}', 'application/json')
                return
            length = int(self.headers.get('Content-Length', '0'))
            try:
                payload = json.loads(self.rfile.read(length).decode('utf-8'))
                updated = state.update_config(payload)
                self._send(200, json.dumps(updated).encode('utf-8'), 'application/json')
            except Exception as exc:
                self._send(400, json.dumps({'error': str(exc)}).encode('utf-8'), 'application/json')

        def log_message(self, format: str, *args) -> None:  # noqa: A002
            return

    return Handler


def _open_capture(source: str, width: int, height: int, fps: int) -> cv2.VideoCapture:
    src: int | str = int(source) if source.isdigit() else source
    cap = cv2.VideoCapture(src)
    if not cap.isOpened():
        raise RuntimeError(f'Cannot open camera/video source: {source}')
    if source.isdigit() or source.startswith('/dev/video'):
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        cap.set(cv2.CAP_PROP_FPS, fps)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    return cap


def _default_model(models_dir: Path, *candidates: str) -> Path:
    for name in candidates:
        cand = models_dir / name
        if cand.is_file():
            return cand
    return models_dir / candidates[0]


def main() -> int:
    models_dir = _HERE / 'models'
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        '--phone-model',
        type=Path,
        default=_default_model(models_dir, 'phone_v1_rk3566_i8.rknn', 'phone_v1_rk3566_fp16.rknn', 'phone_v1_rknn.onnx'),
    )
    parser.add_argument(
        '--pose-model',
        type=Path,
        default=_default_model(
            models_dir,
            'yolo11n_pose_rk3566_hybrid.rknn',
            'yolo11n_pose_rk3566_i8.rknn',
            'yolo11n_pose_rk3566_fp16.rknn',
            'yolo11n_pose_rknn.onnx',
        ),
    )
    parser.add_argument('--backend', choices=['auto', 'rknn', 'onnx'], default='auto')
    parser.add_argument('--source', default='0', help='Camera index/device, video file, image file, or image dir')
    parser.add_argument('--width', type=int, default=640)
    parser.add_argument('--height', type=int, default=480)
    parser.add_argument('--fps', type=int, default=30)
    parser.add_argument('--conf', type=float, default=0.40)
    parser.add_argument('--pose-conf', type=float, default=0.25)
    parser.add_argument('--iou', type=float, default=0.50)
    parser.add_argument('--require-wrist', action='store_true')
    parser.add_argument('--show-pose', action='store_true')
    parser.add_argument(
        '--pose-interval',
        type=int,
        default=3,
        help='Run pose NPU every N consecutive phone frames in camera/video mode (1 = every frame)',
    )
    parser.add_argument('--window', type=int, default=8)
    parser.add_argument('--trigger-ratio', type=float, default=0.5)
    parser.add_argument('--release-ratio', type=float, default=0.25)
    parser.add_argument('--min-hits', type=int, default=3)
    parser.add_argument('--web-host', default='0.0.0.0')
    parser.add_argument('--web-port', type=int, default=8080, help='0 disables HTTP MJPEG preview server')
    parser.add_argument('--display', action='store_true', help='Show local HDMI OpenCV window')
    parser.add_argument('--save-dir', type=Path, default=None, help='Optional directory to save annotated frames')
    parser.add_argument('--max-frames', type=int, default=0, help='Stop after N frames (0 = run until EOF/Ctrl-C)')
    args = parser.parse_args()

    engine = ScenarioCBoardEngine(
        phone_model_path=args.phone_model,
        pose_model_path=args.pose_model,
        backend=args.backend,
        conf_thr=args.conf,
        pose_conf_thr=args.pose_conf,
        nms_iou=args.iou,
        require_wrist=args.require_wrist,
        pose_interval=args.pose_interval,
        window_size=args.window,
        trigger_ratio=args.trigger_ratio,
        release_ratio=args.release_ratio,
        min_hits=args.min_hits,
    )
    print(
        f'Engine ready: backend={engine.backend} phone={engine.phone_model_path.name} '
        f'pose={engine.pose_model_path.name} conf={engine.conf_thr} pose_interval={engine.pose_interval}',
        flush=True,
    )

    state = BoardStreamState(engine, show_pose=args.show_pose)
    httpd = None
    if args.web_port > 0:
        httpd = ThreadingHTTPServer((args.web_host, args.web_port), _make_handler(state))
        threading.Thread(target=httpd.serve_forever, daemon=True).start()
        print(f'Web preview listening on http://{args.web_host}:{args.web_port}', flush=True)

    stop_requested = False

    def _on_signal(_signum, _frame):
        nonlocal stop_requested
        stop_requested = True

    signal.signal(signal.SIGINT, _on_signal)
    signal.signal(signal.SIGTERM, _on_signal)

    if args.save_dir:
        args.save_dir.mkdir(parents=True, exist_ok=True)

    src_path = Path(args.source)
    is_image_mode = src_path.is_dir() or (src_path.is_file() and src_path.suffix.lower() in IMAGE_EXTS)

    try:
        if is_image_mode:
            images = (
                sorted(p for p in src_path.iterdir() if p.suffix.lower() in IMAGE_EXTS)
                if src_path.is_dir()
                else [src_path]
            )
            if args.max_frames > 0:
                images = images[: args.max_frames]
            if not images:
                raise RuntimeError(f'No images found under {src_path}')
            summary_rows: list[dict] = []
            for idx, img_p in enumerate(images, 1):
                if stop_requested:
                    break
                bgr = cv2.imread(str(img_p))
                if bgr is None:
                    raise RuntimeError(f'Cannot read image {img_p}')
                conf_thr, req_wrist, show_pose, pose_interval = state.get_params()
                res = engine.infer_frame(
                    bgr,
                    update_temporal=(not src_path.is_dir()),
                    conf_thr=conf_thr,
                    require_wrist=req_wrist,
                    use_pose_cache=(not src_path.is_dir()),
                    pose_interval=pose_interval,
                )
                annotated = draw_overlay(bgr, res, show_pose=show_pose)
                ok, jpg = cv2.imencode('.jpg', annotated, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
                if ok:
                    state.publish(jpg.tobytes(), res)
                if args.save_dir:
                    cv2.imwrite(str(args.save_dir / f'{img_p.stem}.jpg'), annotated)
                labels = [d['class_name'] for d in res['detections']]
                summary_rows.append({'image': img_p.name, 'labels': labels, 'timing_ms': res['timing_ms']})
                print(
                    f"[{idx}/{len(images)}] {img_p.name}: labels={labels} "
                    f"phone={res['timing_ms']['phone_ms']}ms pose={res['timing_ms']['pose_ms']}ms",
                    flush=True,
                )
            if args.save_dir:
                (args.save_dir / 'summary.json').write_text(
                    json.dumps(summary_rows, ensure_ascii=False, indent=2) + '\n',
                    encoding='utf-8',
                )
        else:
            cap = _open_capture(args.source, args.width, args.height, args.fps)
            frame_count = 0
            ema_fps = 0.0
            last_log = time.perf_counter()
            try:
                while not stop_requested:
                    ok_read, frame = cap.read()
                    if not ok_read or frame is None:
                        break
                    t0 = time.perf_counter()
                    conf_thr, req_wrist, show_pose, pose_interval = state.get_params()
                    res = engine.infer_frame(
                        frame,
                        update_temporal=True,
                        conf_thr=conf_thr,
                        require_wrist=req_wrist,
                        use_pose_cache=True,
                        pose_interval=pose_interval,
                    )
                    inst_fps = 1.0 / max(1e-4, time.perf_counter() - t0)
                    ema_fps = inst_fps if ema_fps == 0.0 else (0.85 * ema_fps + 0.15 * inst_fps)

                    annotated = draw_overlay(frame, res, show_pose=show_pose, fps=ema_fps)
                    ok_jpg, jpg = cv2.imencode('.jpg', annotated, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
                    res['fps'] = round(ema_fps, 1)
                    if ok_jpg:
                        state.publish(jpg.tobytes(), res)
                    if args.save_dir:
                        cv2.imwrite(str(args.save_dir / f'frame_{frame_count:06d}.jpg'), annotated)
                    if args.display:
                        cv2.imshow('TaishanPi Scenario C', annotated)
                        if cv2.waitKey(1) & 0xFF == 27:
                            break

                    frame_count += 1
                    now = time.perf_counter()
                    if now - last_log >= 2.0 or res['temporal']['active']:
                        last_log = now
                        print(
                            f"frame={frame_count} fps={ema_fps:.1f} "
                            f"alert={res['temporal']['label'] or 'safe'} "
                            f"hits={res['temporal']['hit_count']}/{res['temporal']['window_size']} "
                            f"total={res['timing_ms']['total_ms']}ms",
                            flush=True,
                        )
                    if args.max_frames > 0 and frame_count >= args.max_frames:
                        break
            finally:
                cap.release()
                if args.display:
                    cv2.destroyAllWindows()
    finally:
        if httpd is not None:
            httpd.shutdown()
            httpd.server_close()
        engine.close()

    return 0


if __name__ == '__main__':
    raise SystemExit(main())
