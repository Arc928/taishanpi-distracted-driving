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
if (_HERE / 'rknn_postprocess.py').is_file():
    if str(_HERE) not in sys.path:
        sys.path.insert(0, str(_HERE))
    from engine import ScenarioCBoardEngine, draw_overlay  # noqa: E402
else:
    _BASE = _HERE.parent.parent
    if str(_BASE) not in sys.path:
        sys.path.insert(0, str(_BASE))
    from deploy_rknn.board.engine import ScenarioCBoardEngine, draw_overlay  # noqa: E402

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
    <label id="faceWrap"><input id="faceDms" type="checkbox" checked /> 疲劳/转头监测</label>
    <label id="faceOverlayWrap"><input id="showFace" type="checkbox" checked /> 人脸轮廓</label>
    <button id="recalibBtn" onclick="recalibrateFace()">重新校准基线</button>
    <button onclick="resetTemporal()">重置状态机</button>
  </div>
  <div class="card row" id="dmsRow" style="justify-content:space-between; display:none;">
    <div id="dmsSummary" style="font-size:13px; color:#d8e3f0;">DMS 初始化中...</div>
    <div id="dmsAlerts" style="font-size:13px; font-weight:600; color:#8be08e;">SAFE</div>
  </div>
  <div class="card"><pre id="meta">连接中...</pre></div>
</div>
<script>
const confEl = document.getElementById('conf');
const confV = document.getElementById('confv');
const wristEl = document.getElementById('wrist');
const poseEl = document.getElementById('pose');
const poseIntEl = document.getElementById('poseInt');
const faceDmsEl = document.getElementById('faceDms');
const showFaceEl = document.getElementById('showFace');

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
      enable_face: faceDmsEl.checked,
      show_face: showFaceEl.checked,
      ...extra
    })
  });
}
function resetTemporal() { pushConfig({reset_temporal: true}); }
function recalibrateFace() { pushConfig({recalibrate_face: true}); }
confEl.addEventListener('change', () => pushConfig());
wristEl.addEventListener('change', () => pushConfig());
poseEl.addEventListener('change', () => pushConfig());
poseIntEl.addEventListener('change', () => pushConfig());
faceDmsEl.addEventListener('change', () => pushConfig());
showFaceEl.addEventListener('change', () => pushConfig());

async function init() {
  const r = await fetch('/health');
  const h = await r.json();
  confEl.value = h.conf_thr;
  confV.textContent = Number(h.conf_thr).toFixed(2);
  wristEl.checked = !!h.require_wrist;
  poseEl.checked = !!h.show_pose;
  const hasFace = !!h.has_face_dms;
  document.getElementById('faceWrap').style.display = hasFace ? 'flex' : 'none';
  document.getElementById('faceOverlayWrap').style.display = hasFace ? 'flex' : 'none';
  document.getElementById('recalibBtn').style.display = hasFace ? 'inline-block' : 'none';
  document.getElementById('dmsRow').style.display = hasFace ? 'flex' : 'none';
  if (h.enable_face !== undefined) faceDmsEl.checked = !!h.enable_face;
  if (h.show_face !== undefined) showFaceEl.checked = !!h.show_face;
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
      const labels = (t.active_alerts && t.active_alerts.length) ? t.active_alerts.join(', ') : (t.label || '');
      b.textContent = 'ALERT: ' + labels.toUpperCase();
    } else {
      b.className = 'badge safe';
      b.textContent = 'SAFE';
    }
    if (s.face_dms_enabled || t.baseline) {
      const fm = s.face_metrics || {};
      const fat = t.fatigue || {};
      const dist = t.distraction || {};
      const base = t.baseline || {};
      const calTxt = base.calibrated ? '基线已校准' : ('校准中 ' + Math.round((base.progress || 0) * 100) + '%');
      const earTxt = fm.ear !== undefined ? fm.ear.toFixed(2) : '--';
      const marTxt = fm.mar !== undefined ? fm.mar.toFixed(2) : '--';
      const yawTxt = dist.yaw_delta !== null && dist.yaw_delta !== undefined ? (dist.yaw_delta >= 0 ? '+' : '') + dist.yaw_delta.toFixed(0) + '°' : '--';
      const pitTxt = dist.pitch_delta !== null && dist.pitch_delta !== undefined ? (dist.pitch_delta >= 0 ? '+' : '') + dist.pitch_delta.toFixed(0) + '°' : '--';
      const perTxt = Math.round((fat.perclos || 0) * 100) + '%';
      document.getElementById('dmsSummary').textContent =
        calTxt + ' | EAR ' + earTxt + ' | MAR ' + marTxt + ' | PERCLOS ' + perTxt + ' | ΔYaw ' + yawTxt + ' | ΔPitch ' + pitTxt;
      const alEl = document.getElementById('dmsAlerts');
      if (t.active && t.active_alerts && t.active_alerts.length) {
        alEl.style.color = '#ffb3b3';
        alEl.textContent = t.active_alerts.join(' / ').toUpperCase();
      } else {
        alEl.style.color = '#8be08e';
        alEl.textContent = '状态正常';
      }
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


class LatestFrameGrabber:
    """Background camera grabber that keeps only the freshest frame and reconnects on drop."""

    def __init__(
        self,
        cap_factory,
        reconnect_failures: int = 15,
        reconnect_delay_s: float = 0.5,
    ) -> None:
        if reconnect_failures < 1:
            raise ValueError(f'reconnect_failures must be >= 1, got {reconnect_failures}')
        self._cap_factory = cap_factory
        self._reconnect_failures = int(reconnect_failures)
        self._reconnect_delay_s = float(reconnect_delay_s)
        self._cond = threading.Condition()
        self._stop_event = threading.Event()
        self._cap = self._cap_factory()
        self._latest_seq = 0
        self._latest_frame = None
        self._latest_ts = 0.0
        self._unread = False
        self._captured_frames = 0
        self._dropped_frames = 0
        self._reconnect_count = 0
        self._last_error: str | None = None
        self._thread = threading.Thread(target=self._run, name='LatestFrameGrabber', daemon=True)
        self._thread.start()

    def _run(self) -> None:
        consec_fail = 0
        while not self._stop_event.is_set():
            cap = self._cap
            if cap is None:
                try:
                    cap = self._cap_factory()
                    self._cap = cap
                    consec_fail = 0
                    with self._cond:
                        self._reconnect_count += 1
                        self._last_error = None
                except Exception as exc:
                    with self._cond:
                        self._last_error = str(exc)
                    self._stop_event.wait(self._reconnect_delay_s)
                    continue

            ok, frame = cap.read()
            if not ok or frame is None:
                consec_fail += 1
                if consec_fail >= self._reconnect_failures:
                    try:
                        cap.release()
                    except Exception:
                        pass
                    self._cap = None
                    consec_fail = 0
                    self._stop_event.wait(self._reconnect_delay_s)
                else:
                    self._stop_event.wait(0.005)
                continue

            consec_fail = 0
            ts = time.perf_counter()
            with self._cond:
                if self._unread:
                    self._dropped_frames += 1
                self._latest_seq += 1
                self._latest_frame = frame
                self._latest_ts = ts
                self._unread = True
                self._captured_frames += 1
                self._cond.notify_all()

    def get_latest(self, last_seq: int, timeout: float = 1.0):
        """Wait for a frame newer than last_seq; returns (seq, frame, captured_ts)."""
        deadline = time.perf_counter() + max(0.0, float(timeout))
        with self._cond:
            while not self._stop_event.is_set() and self._latest_seq == last_seq:
                remaining = deadline - time.perf_counter()
                if remaining <= 0.0:
                    break
                self._cond.wait(timeout=remaining)
            if self._latest_seq == last_seq or self._latest_frame is None:
                return last_seq, None, 0.0
            self._unread = False
            return self._latest_seq, self._latest_frame, self._latest_ts

    def stats(self) -> dict:
        with self._cond:
            return {
                'captured_frames': self._captured_frames,
                'dropped_frames': self._dropped_frames,
                'reconnect_count': self._reconnect_count,
                'last_error': self._last_error,
            }

    def stop(self) -> None:
        self._stop_event.set()
        with self._cond:
            self._cond.notify_all()
        self._thread.join(timeout=2.0)
        cap = self._cap
        self._cap = None
        if cap is not None:
            try:
                cap.release()
            except Exception:
                pass


class BoardStreamState:
    def __init__(
        self,
        engine: ScenarioCBoardEngine,
        show_pose: bool = False,
        cv_threads: int = 2,
        web_fps: float = 15.0,
        no_async: bool = False,
        enable_face: bool = True,
        show_face: bool = True,
    ) -> None:
        self.engine = engine
        self.lock = threading.Lock()
        self.cond = threading.Condition(self.lock)
        self.conf_thr = engine.conf_thr
        self.require_wrist = engine.require_wrist
        self.show_pose = bool(show_pose)
        self.pose_interval = engine.pose_interval
        self.enable_face = bool(enable_face and engine.has_face_dms)
        self.show_face = bool(show_face)
        self.face_interval = engine.face_interval
        self.cv_threads = int(cv_threads)
        self.web_fps = float(web_fps)
        self.no_async = bool(no_async)
        self.latest_jpeg: bytes | None = None
        self.frame_seq = 0
        self.jpeg_seq = 0
        self.encoded_frames = 0
        self.last_encode_ms = 0.0
        self.active_streams = 0
        self.latest_status: dict = {'ready': True, 'frame_seq': 0}

    def get_params(self) -> tuple[float, bool, bool, int]:
        with self.lock:
            return self.conf_thr, self.require_wrist, self.show_pose, self.pose_interval

    def get_face_params(self) -> tuple[bool, bool, int]:
        with self.lock:
            return self.enable_face, self.show_face, self.face_interval

    def register_stream(self) -> int:
        with self.lock:
            self.active_streams += 1
            return self.active_streams

    def unregister_stream(self) -> int:
        with self.lock:
            self.active_streams = max(0, self.active_streams - 1)
            return self.active_streams

    def has_stream_clients(self) -> bool:
        with self.lock:
            return self.active_streams > 0

    def stream_stats(self) -> dict:
        with self.lock:
            return {
                'active_streams': self.active_streams,
                'encoded_frames': self.encoded_frames,
                'encode_ms': self.last_encode_ms,
            }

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
            if 'enable_face' in payload:
                self.enable_face = bool(payload['enable_face']) and self.engine.has_face_dms
                self.engine.reset_face_cache()
            if 'show_face' in payload:
                self.show_face = bool(payload['show_face'])
            if 'face_interval' in payload:
                fi = int(payload['face_interval'])
                if not 1 <= fi <= 15:
                    raise ValueError('face_interval must be in [1, 15]')
                if fi != self.face_interval:
                    self.face_interval = fi
                    self.engine.reset_face_cache()
            if payload.get('recalibrate_face'):
                self.engine.recalibrate_face()
            elif payload.get('reset_temporal'):
                self.engine.reset_dms()
            return {
                'conf_thr': self.conf_thr,
                'require_wrist': self.require_wrist,
                'show_pose': self.show_pose,
                'pose_interval': self.pose_interval,
                'enable_face': self.enable_face,
                'show_face': self.show_face,
                'face_interval': self.face_interval,
            }

    def update_status(self, status: dict) -> None:
        with self.lock:
            self.frame_seq += 1
            status['frame_seq'] = self.frame_seq
            self.latest_status = status

    def publish_jpeg(self, jpeg_bytes: bytes, encode_ms: float = 0.0) -> None:
        with self.cond:
            self.latest_jpeg = jpeg_bytes
            self.jpeg_seq += 1
            self.encoded_frames += 1
            self.last_encode_ms = round(float(encode_ms), 2)
            self.cond.notify_all()

    def publish(self, jpeg_bytes: bytes, status: dict, encode_ms: float = 0.0) -> None:
        with self.cond:
            self.frame_seq += 1
            status['frame_seq'] = self.frame_seq
            self.latest_status = status
            self.latest_jpeg = jpeg_bytes
            self.jpeg_seq += 1
            self.encoded_frames += 1
            self.last_encode_ms = round(float(encode_ms), 2)
            self.cond.notify_all()


class AsyncMjpegEncoder:
    """Background overlay renderer and JPEG encoder decoupled from inference."""

    def __init__(
        self,
        state: BoardStreamState,
        max_fps: float = 15.0,
        jpeg_quality: int = 80,
    ) -> None:
        self._state = state
        self._min_interval = (1.0 / float(max_fps)) if max_fps > 0 else 0.0
        self._jpeg_quality = int(jpeg_quality)
        self._cond = threading.Condition()
        self._stop = False
        self._pending = None
        self._last_encode_done = 0.0
        self._thread = threading.Thread(target=self._run, name='AsyncMjpegEncoder', daemon=True)
        self._thread.start()

    def submit(self, frame, result: dict, show_pose: bool, fps: float | None, show_face: bool = True) -> None:
        with self._cond:
            if self._stop:
                return
            self._pending = (frame, result, bool(show_pose), fps, bool(show_face))
            self._cond.notify_all()

    def _run(self) -> None:
        while True:
            with self._cond:
                while not self._stop and self._pending is None:
                    self._cond.wait(timeout=0.5)
                if self._stop and self._pending is None:
                    return
                job = self._pending
                self._pending = None
            if job is None:
                continue
            if self._min_interval > 0.0 and self._last_encode_done > 0.0:
                elapsed = time.perf_counter() - self._last_encode_done
                if elapsed < self._min_interval:
                    with self._cond:
                        if not self._stop:
                            self._cond.wait(timeout=min(self._min_interval - elapsed, 0.25))
                        if self._stop and self._pending is None:
                            return
                        if self._pending is not None:
                            job = self._pending
                            self._pending = None
            frame, result, show_pose, fps, show_face = job
            t0 = time.perf_counter()
            annotated = draw_overlay(frame, result, show_pose=show_pose, fps=fps, show_face=show_face)
            ok_jpg, jpg = cv2.imencode('.jpg', annotated, [int(cv2.IMWRITE_JPEG_QUALITY), self._jpeg_quality])
            enc_ms = (time.perf_counter() - t0) * 1000.0
            self._last_encode_done = time.perf_counter()
            if ok_jpg:
                self._state.publish_jpeg(jpg.tobytes(), encode_ms=enc_ms)

    def stop(self) -> None:
        with self._cond:
            self._stop = True
            self._pending = None
            self._cond.notify_all()
        self._thread.join(timeout=2.0)


class _TelemetrySampler:
    """Sample RK3566 thermal/NPU frequency and process RSS at most once per interval."""

    def __init__(self, interval_s: float = 2.0) -> None:
        self._interval_s = float(interval_s)
        self._last_ts = -1e9
        self._cached: dict = {}

    def read(self) -> dict:
        now = time.monotonic()
        if now - self._last_ts < self._interval_s:
            return dict(self._cached)
        self._last_ts = now
        info: dict = {}
        for zp in (
            Path('/sys/class/thermal/thermal_zone0/temp'),
            Path('/sys/class/thermal/thermal_zone1/temp'),
        ):
            if zp.is_file():
                try:
                    val = int(zp.read_text(encoding='utf-8').strip())
                    info['soc_temp_c'] = round(val / 1000.0 if val > 1000 else float(val), 1)
                    break
                except Exception:
                    pass
        devfreq_root = Path('/sys/class/devfreq')
        if devfreq_root.is_dir():
            npu_dirs = sorted(
                list(devfreq_root.glob('*fde40000*')) + list(devfreq_root.glob('*npu*'))
            )
            for d in npu_dirs:
                if not d.is_dir():
                    continue
                try:
                    cur_p = d / 'cur_freq'
                    gov_p = d / 'governor'
                    if cur_p.is_file():
                        info['npu_freq_mhz'] = round(int(cur_p.read_text(encoding='utf-8').strip()) / 1e6, 1)
                    if gov_p.is_file():
                        info['npu_governor'] = gov_p.read_text(encoding='utf-8').strip()
                    break
                except Exception:
                    pass
        status_p = Path('/proc/self/status')
        if status_p.is_file():
            try:
                for line in status_p.read_text(encoding='utf-8').splitlines():
                    if line.startswith('VmRSS:'):
                        kb = int(line.split()[1])
                        info['rss_mib'] = round(kb / 1024.0, 1)
                        break
            except Exception:
                pass
        self._cached = info
        return dict(info)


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
                enable_face, show_face, face_interval = state.get_face_params()
                stream_info = state.stream_stats()
                data = {
                    'ready': True,
                    'backend': state.engine.backend,
                    'phone_model': state.engine.phone_model_path.name,
                    'pose_model': state.engine.pose_model_path.name,
                    'has_face_dms': state.engine.has_face_dms,
                    'face_det_model': state.engine.face_det_model_path.name if state.engine.face_det_model_path else None,
                    'face_lmk_model': state.engine.face_lmk_model_path.name if state.engine.face_lmk_model_path else None,
                    'conf_thr': conf_thr,
                    'require_wrist': require_wrist,
                    'show_pose': show_pose,
                    'pose_interval': pose_interval,
                    'enable_face': enable_face,
                    'show_face': show_face,
                    'face_interval': face_interval,
                    'cv_threads': state.cv_threads,
                    'web_fps': state.web_fps,
                    'no_async': state.no_async,
                    'active_streams': stream_info['active_streams'],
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
                state.register_stream()
                last_seq = -1
                try:
                    while True:
                        with state.cond:
                            if state.jpeg_seq == last_seq:
                                state.cond.wait(timeout=1.0)
                            if state.latest_jpeg is None or state.jpeg_seq == last_seq:
                                continue
                            jpg = state.latest_jpeg
                            last_seq = state.jpeg_seq
                        header = (
                            f'--frame\r\nContent-Type: image/jpeg\r\nContent-Length: {len(jpg)}\r\n\r\n'
                        ).encode('ascii')
                        self.wfile.write(header + jpg + b'\r\n')
                except (BrokenPipeError, ConnectionResetError):
                    return
                finally:
                    state.unregister_stream()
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


def _open_capture(source: str, width: int, height: int, fps: int, fourcc: str = '') -> cv2.VideoCapture:
    src: int | str = int(source) if source.isdigit() else source
    cap = cv2.VideoCapture(src)
    if not cap.isOpened():
        raise RuntimeError(f'Cannot open camera/video source: {source}')
    if source.isdigit() or source.startswith('/dev/video'):
        if fourcc:
            code = fourcc.strip().upper()
            if len(code) != 4:
                raise ValueError(f'--fourcc must be 4 characters (e.g. MJPG or YUYV), got {fourcc!r}')
            cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*code))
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


def _resolve_optional_face_models(
    models_dir: Path,
    det_arg: Path | None,
    lmk_arg: Path | None,
    disabled: bool,
) -> tuple[Path | None, Path | None]:
    if disabled:
        return None, None
    if det_arg is not None or lmk_arg is not None:
        if det_arg is None or lmk_arg is None:
            raise ValueError('Must specify both --face-det-model and --face-lmk-model together')
        return det_arg, lmk_arg
    for det_name, lmk_name in (
        ('retinaface_mobile320_rk3566_i8.rknn', 'landmark_2d106_rk3566_fp16.rknn'),
        ('retinaface_mobile320_rk3566_fp16.rknn', 'landmark_2d106_rk3566_fp16.rknn'),
        ('retinaface_mobile320_rk3566_i8.rknn', 'landmark_2d106_rk3566_i8.rknn'),
        ('RetinaFace_mobile320.onnx', '2d106det.onnx'),
    ):
        det_p = models_dir / det_name
        lmk_p = models_dir / lmk_name
        if det_p.is_file() and lmk_p.is_file():
            return det_p, lmk_p
    return None, None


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
    parser.add_argument(
        '--face-det-model',
        type=Path,
        default=None,
        help='Optional RetinaFace (.rknn or .onnx) for Phase 4A fatigue & head-turn monitoring',
    )
    parser.add_argument(
        '--face-lmk-model',
        type=Path,
        default=None,
        help='Optional 2d106det (.rknn or .onnx) for 106-pt facial landmarks',
    )
    parser.add_argument('--face-conf', type=float, default=0.50)
    parser.add_argument('--face-interval', type=int, default=2, help='Run RetinaFace every N frames (1 = every frame)')
    parser.add_argument('--no-face-dms', action='store_true', help='Disable Phase 4A face DMS even if models exist')
    parser.add_argument('--hide-face-overlay', action='store_true', help='Hide face eye/mouth contour overlay')
    parser.add_argument('--backend', choices=['auto', 'rknn_zc', 'rknn', 'onnx'], default='auto')
    parser.add_argument('--source', default='0', help='Camera index/device, video file, image file, or image dir')
    parser.add_argument('--width', type=int, default=640)
    parser.add_argument('--height', type=int, default=480)
    parser.add_argument('--fps', type=int, default=30)
    parser.add_argument('--fourcc', default='', help='Optional V4L2 FOURCC pixel format (e.g. MJPG, YUYV)')
    parser.add_argument('--cv-threads', type=int, default=2, help='OpenCV worker threads (0 leaves default)')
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
    parser.add_argument(
        '--pose-refresh-dist',
        type=float,
        default=0.75,
        help='Force immediate pose refresh if phone center moves > ratio * head_scale (0 disables)',
    )
    parser.add_argument('--window', type=int, default=8)
    parser.add_argument('--trigger-ratio', type=float, default=0.5)
    parser.add_argument('--release-ratio', type=float, default=0.25)
    parser.add_argument('--min-hits', type=int, default=3)
    parser.add_argument('--web-host', default='0.0.0.0')
    parser.add_argument('--web-port', type=int, default=8080, help='0 disables HTTP MJPEG preview server')
    parser.add_argument('--web-fps', type=float, default=15.0, help='Max MJPEG encode FPS when clients watch (0=unlimited)')
    parser.add_argument('--jpeg-quality', type=int, default=80)
    parser.add_argument('--no-async', action='store_true', help='Disable threaded camera grabber and async MJPEG encoding')
    parser.add_argument('--display', action='store_true', help='Show local HDMI OpenCV window')
    parser.add_argument('--save-dir', type=Path, default=None, help='Optional directory to save annotated frames')
    parser.add_argument('--max-frames', type=int, default=0, help='Stop after N frames (0 = run until EOF/Ctrl-C)')
    args = parser.parse_args()

    if args.cv_threads > 0:
        cv2.setNumThreads(args.cv_threads)

    face_det_path, face_lmk_path = _resolve_optional_face_models(
        models_dir, args.face_det_model, args.face_lmk_model, args.no_face_dms
    )

    engine = ScenarioCBoardEngine(
        phone_model_path=args.phone_model,
        pose_model_path=args.pose_model,
        backend=args.backend,
        conf_thr=args.conf,
        pose_conf_thr=args.pose_conf,
        nms_iou=args.iou,
        require_wrist=args.require_wrist,
        pose_interval=args.pose_interval,
        pose_refresh_dist_ratio=args.pose_refresh_dist,
        window_size=args.window,
        trigger_ratio=args.trigger_ratio,
        release_ratio=args.release_ratio,
        min_hits=args.min_hits,
        face_det_model_path=face_det_path,
        face_lmk_model_path=face_lmk_path,
        face_conf_thr=args.face_conf,
        face_interval=args.face_interval,
    )
    face_info = (
        f"face_dms=on({engine.face_det_model_path.name}+{engine.face_lmk_model_path.name}, interval={engine.face_interval})"
        if engine.has_face_dms
        else 'face_dms=off'
    )
    print(
        f'Engine ready: backend={engine.backend} phone={engine.phone_model_path.name} '
        f'pose={engine.pose_model_path.name} conf={engine.conf_thr} '
        f'pose_interval={engine.pose_interval} {face_info} async={not args.no_async} cv_threads={args.cv_threads}',
        flush=True,
    )

    state = BoardStreamState(
        engine,
        show_pose=args.show_pose,
        cv_threads=args.cv_threads,
        web_fps=args.web_fps,
        no_async=args.no_async,
        enable_face=engine.has_face_dms,
        show_face=not args.hide_face_overlay,
    )
    httpd = None
    encoder = None
    if args.web_port > 0:
        httpd = ThreadingHTTPServer((args.web_host, args.web_port), _make_handler(state))
        threading.Thread(target=httpd.serve_forever, daemon=True).start()
        print(f'Web preview listening on http://{args.web_host}:{args.web_port}', flush=True)
        if not args.no_async:
            encoder = AsyncMjpegEncoder(state, max_fps=args.web_fps, jpeg_quality=args.jpeg_quality)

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
    is_camera = (not is_image_mode) and (args.source.isdigit() or args.source.startswith('/dev/video'))
    telemetry = _TelemetrySampler(interval_s=2.0)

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
                enable_face, show_face, face_interval = state.get_face_params()
                res = engine.infer_frame(
                    bgr,
                    update_temporal=(not src_path.is_dir()),
                    conf_thr=conf_thr,
                    require_wrist=req_wrist,
                    use_pose_cache=(not src_path.is_dir()),
                    pose_interval=pose_interval,
                    enable_face=enable_face,
                    face_interval=face_interval,
                )
                need_preview = (args.web_port > 0) and (not src_path.is_dir() or state.has_stream_clients())
                if args.save_dir or need_preview:
                    annotated = draw_overlay(bgr, res, show_pose=show_pose, show_face=show_face)
                    if args.save_dir:
                        cv2.imwrite(str(args.save_dir / f'{img_p.stem}.jpg'), annotated)
                    if need_preview:
                        t_enc0 = time.perf_counter()
                        ok, jpg = cv2.imencode('.jpg', annotated, [int(cv2.IMWRITE_JPEG_QUALITY), args.jpeg_quality])
                        enc_ms = (time.perf_counter() - t_enc0) * 1000.0
                        if ok:
                            state.publish(jpg.tobytes(), res, encode_ms=enc_ms)
                        else:
                            state.update_status(res)
                    else:
                        state.update_status(res)
                else:
                    state.update_status(res)
                labels = [d['class_name'] for d in res['detections']]
                summary_rows.append({
                    'image': img_p.name,
                    'labels': labels,
                    'face_metrics': res.get('face_metrics'),
                    'timing_ms': res['timing_ms'],
                })
                fm = res.get('face_metrics') or {}
                face_str = (
                    f" face=(EAR {fm['ear']:.2f}, MAR {fm['mar']:.2f}, Y {fm['yaw_deg']:+.0f}, P {fm['pitch_deg']:+.0f})"
                    if fm
                    else ''
                )
                face_time = (
                    f" face={res['timing_ms'].get('face_det_ms', 0.0)}+{res['timing_ms'].get('face_lmk_ms', 0.0)}ms"
                    if res.get('face_dms_enabled')
                    else ''
                )
                print(
                    f"[{idx}/{len(images)}] {img_p.name}: labels={labels}{face_str} "
                    f"phone={res['timing_ms']['phone_ms']}ms pose={res['timing_ms']['pose_ms']}ms{face_time}",
                    flush=True,
                )
            if args.save_dir:
                (args.save_dir / 'summary.json').write_text(
                    json.dumps(summary_rows, ensure_ascii=False, indent=2) + '\n',
                    encoding='utf-8',
                )
        else:
            use_async_capture = is_camera and (not args.no_async)
            grabber = (
                LatestFrameGrabber(
                    lambda: _open_capture(args.source, args.width, args.height, args.fps, fourcc=args.fourcc)
                )
                if use_async_capture
                else None
            )
            cap = None if use_async_capture else _open_capture(
                args.source, args.width, args.height, args.fps, fourcc=args.fourcc
            )
            frame_count = 0
            ema_fps = 0.0
            last_seq = 0
            last_log = time.perf_counter()
            loop_prev = time.perf_counter()
            try:
                while not stop_requested:
                    t_wait0 = time.perf_counter()
                    if grabber is not None:
                        seq, frame, _ = grabber.get_latest(last_seq, timeout=1.0)
                        if frame is None:
                            continue
                        last_seq = seq
                    else:
                        ok_read, frame = cap.read()
                        if not ok_read or frame is None:
                            break
                    capture_wait_ms = (time.perf_counter() - t_wait0) * 1000.0

                    conf_thr, req_wrist, show_pose, pose_interval = state.get_params()
                    enable_face, show_face, face_interval = state.get_face_params()
                    res = engine.infer_frame(
                        frame,
                        update_temporal=True,
                        conf_thr=conf_thr,
                        require_wrist=req_wrist,
                        use_pose_cache=True,
                        pose_interval=pose_interval,
                        enable_face=enable_face,
                        face_interval=face_interval,
                    )
                    now_loop = time.perf_counter()
                    inst_fps = 1.0 / max(1e-4, now_loop - loop_prev)
                    loop_prev = now_loop
                    ema_fps = inst_fps if ema_fps == 0.0 else (0.85 * ema_fps + 0.15 * inst_fps)

                    stream_stats = state.stream_stats()
                    grab_stats = grabber.stats() if grabber is not None else {}
                    res['fps'] = round(ema_fps, 1)
                    res['pipeline'] = {
                        'async_capture': use_async_capture,
                        'async_encode': encoder is not None,
                        'capture_wait_ms': round(capture_wait_ms, 2),
                        'active_streams': stream_stats['active_streams'],
                        'encoded_frames': stream_stats['encoded_frames'],
                        'encode_ms': stream_stats['encode_ms'],
                        'captured_frames': grab_stats.get('captured_frames', frame_count + 1),
                        'dropped_frames': grab_stats.get('dropped_frames', 0),
                        'reconnect_count': grab_stats.get('reconnect_count', 0),
                    }
                    board_info = telemetry.read()
                    if board_info:
                        res['board'] = board_info

                    need_local = bool(args.save_dir or args.display)
                    need_preview = (args.web_port > 0) and (stream_stats['active_streams'] > 0)
                    if need_local:
                        annotated = draw_overlay(frame, res, show_pose=show_pose, fps=ema_fps, show_face=show_face)
                        if args.save_dir:
                            cv2.imwrite(str(args.save_dir / f'frame_{frame_count:06d}.jpg'), annotated)
                        if args.display:
                            cv2.imshow('TaishanPi Scenario C', annotated)
                            if cv2.waitKey(1) & 0xFF == 27:
                                break
                        if need_preview:
                            t_enc0 = time.perf_counter()
                            ok_jpg, jpg = cv2.imencode(
                                '.jpg', annotated, [int(cv2.IMWRITE_JPEG_QUALITY), args.jpeg_quality]
                            )
                            enc_ms = (time.perf_counter() - t_enc0) * 1000.0
                            if ok_jpg:
                                state.publish(jpg.tobytes(), res, encode_ms=enc_ms)
                            else:
                                state.update_status(res)
                        else:
                            state.update_status(res)
                    else:
                        state.update_status(res)
                        if need_preview:
                            if encoder is not None:
                                encoder.submit(frame, res, show_pose=show_pose, fps=ema_fps, show_face=show_face)
                            else:
                                t_enc0 = time.perf_counter()
                                annotated = draw_overlay(frame, res, show_pose=show_pose, fps=ema_fps, show_face=show_face)
                                ok_jpg, jpg = cv2.imencode(
                                    '.jpg', annotated, [int(cv2.IMWRITE_JPEG_QUALITY), args.jpeg_quality]
                                )
                                enc_ms = (time.perf_counter() - t_enc0) * 1000.0
                                if ok_jpg:
                                    state.publish_jpeg(jpg.tobytes(), encode_ms=enc_ms)

                    frame_count += 1
                    now = time.perf_counter()
                    if now - last_log >= 2.0 or res['temporal']['active']:
                        last_log = now
                        print(
                            f"frame={frame_count} fps={ema_fps:.1f} "
                            f"alert={res['temporal']['label'] or 'safe'} "
                            f"hits={res['temporal']['hit_count']}/{res['temporal']['window_size']} "
                            f"total={res['timing_ms']['total_ms']}ms "
                            f"drops={res['pipeline']['dropped_frames']} streams={stream_stats['active_streams']}",
                            flush=True,
                        )
                    if args.max_frames > 0 and frame_count >= args.max_frames:
                        break
            finally:
                if grabber is not None:
                    grabber.stop()
                if cap is not None:
                    cap.release()
                if args.display:
                    cv2.destroyAllWindows()
    finally:
        if encoder is not None:
            encoder.stop()
        if httpd is not None:
            httpd.shutdown()
            httpd.server_close()
        engine.close()

    return 0


if __name__ == '__main__':
    raise SystemExit(main())
