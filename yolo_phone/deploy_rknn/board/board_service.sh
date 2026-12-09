#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PY_BIN="${SCRIPT_DIR}/.venv_board/bin/python"
RUN_SCRIPT="${SCRIPT_DIR}/run_board.py"
PID_FILE="${SCRIPT_DIR}/run_board.pid"
LOG_FILE="${SCRIPT_DIR}/run_board.log"

BOARD_SOURCE="${BOARD_SOURCE:-/dev/video0}"
BOARD_WIDTH="${BOARD_WIDTH:-640}"
BOARD_HEIGHT="${BOARD_HEIGHT:-480}"
BOARD_FPS="${BOARD_FPS:-30}"
BOARD_PORT="${BOARD_PORT:-8080}"
BOARD_WEB_FPS="${BOARD_WEB_FPS:-15}"
BOARD_CV_THREADS="${BOARD_CV_THREADS:-2}"
BOARD_SHOW_POSE="${BOARD_SHOW_POSE:-1}"
BOARD_START_TIMEOUT="${BOARD_START_TIMEOUT:-25}"

print_usage() {
  cat <<'EOF'
用法: ./board_service.sh [命令] [选项]

命令（无参数默认执行 start）:
  start [-- <run_board.py 额外参数...>]    后台启动板端检测与网页服务，并等待 /health 就绪
  stop                                      优雅停止板端服务并清理 PID 文件
  restart [-- <run_board.py 额外参数...>]  先停止再启动板端服务
  status                                    查看进程状态、推理后端、FPS 与板载温度/NPU频率
  logs [-f | -n <行数>]                     查看运行日志（默认最近 50 行；-f 实时跟踪）
  help | -h | --help                        显示本帮助

常用环境变量覆盖:
  BOARD_SOURCE=/dev/video0      摄像头设备或视频/图片路径
  BOARD_WIDTH=640               采集宽度
  BOARD_HEIGHT=480              采集高度
  BOARD_FPS=30                  采集帧率
  BOARD_PORT=8080               HTTP 网页预览端口（设为 0 关闭网页服务）
  BOARD_WEB_FPS=15              MJPEG 最大编码帧率
  BOARD_CV_THREADS=2            OpenCV 工作线程数
  BOARD_SHOW_POSE=1             设为 1 传 --show-pose，设为 0 不传
  BOARD_START_TIMEOUT=25        等待服务就绪超时秒数
EOF
}

is_process_alive() {
  local pid="$1"
  [[ "$pid" =~ ^[0-9]+$ ]] || return 1
  kill -0 "$pid" 2>/dev/null || return 1
  if [[ -r "/proc/${pid}/stat" ]]; then
    local state
    state="$(sed -n 's/^.*) \([^ ]\) .*$/\1/p' "/proc/${pid}/stat" 2>/dev/null || true)"
    [[ "$state" != "Z" && "$state" != "X" ]] || return 1
  else
    local ps_state
    ps_state="$(ps -p "$pid" -o stat= 2>/dev/null | tr -d '[:space:]' || true)"
    [[ "${ps_state:0:1}" != "Z" && "${ps_state:0:1}" != "X" ]] || return 1
  fi
  return 0
}

read_cmdline() {
  local pid="$1"
  if [[ -r "/proc/${pid}/cmdline" ]]; then
    tr '\0' ' ' < "/proc/${pid}/cmdline" 2>/dev/null || true
  else
    ps -p "$pid" -o args= 2>/dev/null || true
  fi
}

is_board_pid() {
  local pid="$1"
  is_process_alive "$pid" || return 1
  local cmdline
  cmdline="$(read_cmdline "$pid")"
  [[ "$cmdline" == *"run_board.py"* ]]
}

find_running_pid() {
  if [[ -f "$PID_FILE" ]]; then
    local file_pid
    file_pid="$(tr -d '[:space:]' < "$PID_FILE" 2>/dev/null || true)"
    if is_board_pid "$file_pid"; then
      printf '%s\n' "$file_pid"
      return 0
    fi
  fi

  local cand
  while IFS= read -r cand; do
    [[ -n "$cand" ]] || continue
    [[ "$cand" != "$$" && "$cand" != "$PPID" ]] || continue
    if is_board_pid "$cand"; then
      printf '%s\n' "$cand"
      return 0
    fi
  done < <(pgrep -f '[p]ython.*run_board\.py' 2>/dev/null || true)

  return 1
}

collect_all_pids() {
  local -a pids=()
  local seen=" "
  local cand

  if [[ -f "$PID_FILE" ]]; then
    cand="$(tr -d '[:space:]' < "$PID_FILE" 2>/dev/null || true)"
    if [[ -n "$cand" ]] && is_board_pid "$cand"; then
      pids+=("$cand")
      seen="${seen}${cand} "
    fi
  fi

  while IFS= read -r cand; do
    [[ -n "$cand" ]] || continue
    [[ "$cand" != "$$" && "$cand" != "$PPID" ]] || continue
    if is_board_pid "$cand" && [[ "$seen" != *" ${cand} "* ]]; then
      pids+=("$cand")
      seen="${seen}${cand} "
    fi
  done < <(pgrep -f '[p]ython.*run_board\.py' 2>/dev/null || true)

  if (( ${#pids[@]} > 0 )); then
    printf '%s\n' "${pids[@]}"
  fi
}

detect_board_ip() {
  local ip=""
  if command -v hostname >/dev/null 2>&1; then
    ip="$(hostname -I 2>/dev/null | awk '{for(i=1;i<=NF;i++) if($i !~ /^127\./ && $i !~ /:/) {print $i; exit}}' || true)"
  fi
  if [[ -z "$ip" ]] && command -v ip >/dev/null 2>&1; then
    ip="$(ip -4 -o addr show scope global 2>/dev/null | awk '{split($4,a,"/"); print a[1]; exit}' || true)"
  fi
  printf '%s\n' "${ip:-127.0.0.1}"
}

extract_port_from_cmdline() {
  local pid="$1"
  local default_port="$2"
  local cmdline
  cmdline="$(read_cmdline "$pid")"
  local port=""
  if [[ -n "$cmdline" ]]; then
    local -a tokens=()
    read -r -a tokens <<< "$cmdline"
    local i=0
    while (( i < ${#tokens[@]} )); do
      case "${tokens[$i]}" in
        --web-port=*)
          port="${tokens[$i]#--web-port=}"
          ;;
        --web-port)
          if (( i + 1 < ${#tokens[@]} )); then
            port="${tokens[$((i + 1))]}"
            ((i++))
          fi
          ;;
      esac
      ((i++))
    done
  fi
  printf '%s\n' "${port:-$default_port}"
}

require_runtime() {
  if [[ ! -x "$PY_BIN" ]]; then
    echo "[FAIL] 未找到板端 Python 环境: $PY_BIN" >&2
    echo "       请先在 $SCRIPT_DIR 运行 ./setup_debian13.sh" >&2
    return 1
  fi
  if [[ ! -f "$RUN_SCRIPT" ]]; then
    echo "[FAIL] 未找到启动脚本: $RUN_SCRIPT" >&2
    return 1
  fi
}

query_health_summary() {
  local port="$1"
  "$PY_BIN" - "$port" <<'PY'
import json
import sys
from urllib.request import urlopen

port = int(sys.argv[1])
if port <= 0:
    sys.exit(2)
with urlopen(f'http://127.0.0.1:{port}/health', timeout=1.5) as resp:
    data = json.load(resp)
if not data.get('ready'):
    sys.exit(1)
face_part = ''
if data.get('has_face_dms'):
    face_part = (
        f" face_dms={'on' if data.get('enable_face') else 'paused'}"
        f"({data.get('face_det_model')}+{data.get('face_lmk_model')}, interval={data.get('face_interval')})"
    )
print(
    f"backend={data.get('backend')} "
    f"phone={data.get('phone_model')} "
    f"pose={data.get('pose_model')} "
    f"conf={data.get('conf_thr')} "
    f"pose_interval={data.get('pose_interval')}{face_part}"
)
PY
}

query_status_detail() {
  local port="$1"
  local pid="$2"
  local ip="$3"
  "$PY_BIN" - "$port" "$pid" "$ip" <<'PY'
import json
import sys
from urllib.request import urlopen

port = int(sys.argv[1])
pid = sys.argv[2]
ip = sys.argv[3]

if port <= 0:
    print(f'[RUNNING] 板端服务运行中 (PID={pid}, web-port=0 仅本地推理模式)')
    sys.exit(0)

try:
    with urlopen(f'http://127.0.0.1:{port}/health', timeout=2.0) as resp:
        health = json.load(resp)
except Exception as exc:
    print(f'[WARN] 进程存活 (PID={pid})，但无法连接 http://127.0.0.1:{port}/health: {exc}')
    sys.exit(0)

status = {}
try:
    with urlopen(f'http://127.0.0.1:{port}/status', timeout=2.0) as resp:
        status = json.load(resp)
except Exception:
    status = {}

print(f'[RUNNING] 板端服务运行中 (PID={pid})')
print(f'  页面地址: http://{ip}:{port}')
print(
    f"  推理配置: backend={health.get('backend')} | phone={health.get('phone_model')} "
    f"| pose={health.get('pose_model')} | conf={health.get('conf_thr')} "
    f"| pose_interval={health.get('pose_interval')} | streams={health.get('active_streams')}"
)
if health.get('has_face_dms'):
    print(
        f"  人脸 DMS: enabled={health.get('enable_face')} | det={health.get('face_det_model')} "
        f"| lmk={health.get('face_lmk_model')} | face_interval={health.get('face_interval')}"
    )
if status:
    temporal = status.get('temporal') or {}
    timing = status.get('timing_ms') or {}
    board = status.get('board') or {}
    pipeline = status.get('pipeline') or {}
    alert_label = temporal.get('label') or 'safe'
    face_ms = ''
    if 'face_det_ms' in timing or 'face_lmk_ms' in timing:
        face_ms = f" (face={timing.get('face_det_ms', 0.0)}+{timing.get('face_lmk_ms', 0.0)}ms)"
    print(
        f"  运行状态: fps={status.get('fps')} | alert={alert_label} "
        f"(active={temporal.get('active')}, hits={temporal.get('hit_count')}/{temporal.get('window_size')}) "
        f"| total_ms={timing.get('total_ms')}{face_ms} | drops={pipeline.get('dropped_frames')}"
    )
    if health.get('has_face_dms'):
        fm = status.get('face_metrics') or {}
        base = temporal.get('baseline') or {}
        cal_s = 'OK' if base.get('calibrated') else f"{int(round(100 * float(base.get('progress', 0.0))))}%"
        if fm:
            print(
                f"  人脸指标: cal={cal_s} | EAR={fm.get('ear'):.3f} MAR={fm.get('mar'):.3f} "
                f"| Yaw={fm.get('yaw_deg'):+.1f} Pitch={fm.get('pitch_deg'):+.1f}"
            )
        else:
            print(f"  人脸指标: cal={cal_s} | face_detected=False")
    if board:
        print(
            f"  硬件遥测: soc_temp={board.get('soc_temp_c')}C | "
            f"npu={board.get('npu_freq_mhz')}MHz ({board.get('npu_governor')}) | "
            f"rss={board.get('rss_mib')}MiB"
        )
PY
}

dump_log_tail() {
  if [[ -f "$LOG_FILE" ]]; then
    echo "--- 最近日志 ($LOG_FILE) ---" >&2
    tail -n 40 "$LOG_FILE" >&2 || true
  fi
}

do_start() {
  if [[ "${1:-}" == "--" ]]; then
    shift
  fi
  local -a extra_args=("$@")

  require_runtime

  local effective_port="$BOARD_PORT"
  local effective_source="$BOARD_SOURCE"
  local i=0
  while (( i < ${#extra_args[@]} )); do
    case "${extra_args[$i]}" in
      --web-port=*)
        effective_port="${extra_args[$i]#--web-port=}"
        ;;
      --web-port)
        if (( i + 1 < ${#extra_args[@]} )); then
          effective_port="${extra_args[$((i + 1))]}"
          ((i++))
        fi
        ;;
      --source=*)
        effective_source="${extra_args[$i]#--source=}"
        ;;
      --source)
        if (( i + 1 < ${#extra_args[@]} )); then
          effective_source="${extra_args[$((i + 1))]}"
          ((i++))
        fi
        ;;
    esac
    ((i++))
  done

  local existing_pid=""
  if existing_pid="$(find_running_pid)"; then
    printf '%s\n' "$existing_pid" > "$PID_FILE"
    local running_port
    running_port="$(extract_port_from_cmdline "$existing_pid" "$effective_port")"
    local ip
    ip="$(detect_board_ip)"
    echo "[OK] 板端服务已在运行 (PID=${existing_pid})"
    if [[ "$running_port" =~ ^[0-9]+$ ]] && (( running_port > 0 )); then
      local summary=""
      if summary="$(query_health_summary "$running_port" 2>/dev/null)"; then
        echo "     ${summary}"
      fi
      echo "     访问地址: http://${ip}:${running_port}"
    else
      echo "     当前运行在无网页模式 (--web-port ${running_port})"
    fi
    return 0
  fi

  rm -f "$PID_FILE"

  if [[ "$effective_source" == /dev/video* && ! -e "$effective_source" ]]; then
    echo "[FAIL] 未找到摄像头设备: $effective_source" >&2
    ls -l /dev/video* 2>/dev/null || echo "       当前无 /dev/video* 设备节点" >&2
    return 1
  fi

  if [[ -f "$LOG_FILE" ]]; then
    mv -f "$LOG_FILE" "${LOG_FILE}.prev"
  fi

  local -a cmd=(
    "$PY_BIN" -u "$RUN_SCRIPT"
    --source "$BOARD_SOURCE"
    --width "$BOARD_WIDTH"
    --height "$BOARD_HEIGHT"
    --fps "$BOARD_FPS"
    --web-port "$BOARD_PORT"
    --web-fps "$BOARD_WEB_FPS"
    --cv-threads "$BOARD_CV_THREADS"
  )
  if [[ "$BOARD_SHOW_POSE" == "1" || "$BOARD_SHOW_POSE" == "true" ]]; then
    cmd+=(--show-pose)
  fi
  if (( ${#extra_args[@]} > 0 )); then
    cmd+=("${extra_args[@]}")
  fi

  (
    cd "$SCRIPT_DIR"
    nohup "${cmd[@]}" </dev/null >"$LOG_FILE" 2>&1 &
    printf '%s\n' "$!" > "$PID_FILE"
  )
  local new_pid
  new_pid="$(tr -d '[:space:]' < "$PID_FILE" 2>/dev/null || true)"
  if [[ -z "$new_pid" ]]; then
    echo "[FAIL] 无法记录启动 PID" >&2
    return 1
  fi

  if [[ "$effective_port" == "0" ]]; then
    sleep 1
    if is_process_alive "$new_pid"; then
      echo "[OK] 板端服务已启动 (PID=${new_pid}, 无网页模式 --web-port 0)"
      echo "     日志文件: $LOG_FILE"
      return 0
    fi
    rm -f "$PID_FILE"
    echo "[FAIL] 板端服务启动后立即退出" >&2
    dump_log_tail
    return 1
  fi

  local deadline=$(( $(date +%s) + BOARD_START_TIMEOUT ))
  local summary=""
  while true; do
    if ! is_process_alive "$new_pid"; then
      rm -f "$PID_FILE"
      echo "[FAIL] 板端服务启动失败并提前退出 (PID=${new_pid})" >&2
      dump_log_tail
      return 1
    fi
    if summary="$(query_health_summary "$effective_port" 2>/dev/null)"; then
      local ip
      ip="$(detect_board_ip)"
      echo "[OK] 板端服务启动成功 (PID=${new_pid})"
      echo "     ${summary}"
      echo "     访问地址: http://${ip}:${effective_port}"
      echo "     日志文件: $LOG_FILE"
      return 0
    fi
    if (( $(date +%s) >= deadline )); then
      echo "[FAIL] 等待 /health 就绪超时 (${BOARD_START_TIMEOUT}s, PID=${new_pid})" >&2
      dump_log_tail
      return 1
    fi
    sleep 0.5
  done
}

do_stop() {
  local -a pids=()
  local pid
  while IFS= read -r pid; do
    [[ -n "$pid" ]] && pids+=("$pid")
  done < <(collect_all_pids)

  if (( ${#pids[@]} == 0 )); then
    rm -f "$PID_FILE"
    echo "[OK] 板端服务当前未运行"
    return 0
  fi

  echo "[INFO] 正在停止板端服务 (PID: ${pids[*]})..."
  for pid in "${pids[@]}"; do
    kill -TERM "$pid" 2>/dev/null || true
  done

  local i
  for (( i = 0; i < 25; i++ )); do
    local any_alive=0
    for pid in "${pids[@]}"; do
      if is_process_alive "$pid"; then
        any_alive=1
        break
      fi
    done
    if (( any_alive == 0 )); then
      break
    fi
    sleep 0.2
  done

  local -a stubborn=()
  for pid in "${pids[@]}"; do
    if is_process_alive "$pid"; then
      stubborn+=("$pid")
    fi
  done
  if (( ${#stubborn[@]} > 0 )); then
    echo "[WARN] 进程未在 5s 内退出，发送 SIGKILL (PID: ${stubborn[*]})"
    for pid in "${stubborn[@]}"; do
      kill -KILL "$pid" 2>/dev/null || true
    done
    sleep 0.5
  fi

  rm -f "$PID_FILE"
  echo "[OK] 板端服务已停止"
}

do_status() {
  local pid=""
  if ! pid="$(find_running_pid)"; then
    rm -f "$PID_FILE"
    echo "[STOPPED] 板端服务未运行"
    return 3
  fi
  printf '%s\n' "$pid" > "$PID_FILE"
  local port
  port="$(extract_port_from_cmdline "$pid" "$BOARD_PORT")"
  local ip
  ip="$(detect_board_ip)"
  if [[ -x "$PY_BIN" ]]; then
    query_status_detail "$port" "$pid" "$ip"
  else
    echo "[RUNNING] 板端服务运行中 (PID=${pid}, 未找到 $PY_BIN 无法查询 HTTP 状态)"
  fi
}

do_logs() {
  local follow=0
  local lines=50
  while (( $# > 0 )); do
    case "$1" in
      -f|--follow)
        follow=1
        shift
        ;;
      -n|--lines)
        if (( $# < 2 )); then
          echo "[FAIL] $1 需要指定行数" >&2
          return 2
        fi
        lines="$2"
        shift 2
        ;;
      -n*)
        lines="${1#-n}"
        shift
        ;;
      *)
        if [[ "$1" =~ ^[0-9]+$ ]]; then
          lines="$1"
          shift
        else
          echo "[FAIL] logs 未知参数: $1" >&2
          return 2
        fi
        ;;
    esac
  done

  if [[ ! -f "$LOG_FILE" ]]; then
    echo "[INFO] 暂无日志文件: $LOG_FILE"
    return 0
  fi

  if (( follow == 1 )); then
    exec tail -n "$lines" -f "$LOG_FILE"
  else
    tail -n "$lines" "$LOG_FILE"
  fi
}

main() {
  local subcmd="start"
  if (( $# > 0 )); then
    case "$1" in
      start|stop|restart|status|logs|help|-h|--help)
        subcmd="$1"
        shift
        ;;
      --*)
        subcmd="start"
        ;;
      *)
        echo "[FAIL] 未知命令: $1" >&2
        print_usage >&2
        return 2
        ;;
    esac
  fi

  case "$subcmd" in
    start)
      do_start "$@"
      ;;
    stop)
      do_stop
      ;;
    restart)
      do_stop
      do_start "$@"
      ;;
    status)
      do_status
      ;;
    logs)
      do_logs "$@"
      ;;
    help|-h|--help)
      print_usage
      ;;
  esac
}

main "$@"
