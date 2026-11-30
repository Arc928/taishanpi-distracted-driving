#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
LOCAL_BOARD_SCRIPT="${SCRIPT_DIR}/board/board_service.sh"

BOARD_USER="${BOARD_USER:-arc928}"
BOARD_IP="${BOARD_IP:-192.168.2.3}"
BOARD_HOST="${BOARD_HOST:-${BOARD_USER}@${BOARD_IP}}"
BOARD_DIR="${BOARD_DIR:-taishanpi_board_app}"
BOARD_PORT="${BOARD_PORT:-8080}"

SSH_OPTS=(
  -o ConnectTimeout=4
  -o BatchMode=yes
  -o ServerAliveInterval=5
  -o ServerAliveCountMax=2
)

print_usage() {
  cat <<'EOF'
用法: ./yolo_phone/deploy_rknn/board_ctl.sh [命令] [选项]

从本机 Mac 一键通过 SSH 启停与查看泰山派 RK3566 板端服务（无参数默认执行 start）。

命令:
  start [--open] [-- <run_board.py 参数...>]    同步脚本并启动板端服务；加 --open 启动后自动打开网页
  stop                                          停止板端服务
  restart [--open] [-- <run_board.py 参数...>]  重启板端服务
  status                                        查看板端运行状态、FPS、温度与 NPU 频率
  logs [-f | -n <行数>]                         查看板端运行日志（-f 实时跟踪）
  open                                          在默认浏览器打开板端监控网页
  sync                                          强制同步 board/board_service.sh 到板端
  npu [status|performance|ondemand]             查看或切换板端 NPU 调频器
  help | -h | --help                            显示本帮助

示例:
  ./yolo_phone/deploy_rknn/board_ctl.sh                          # 一键启动板端服务
  ./yolo_phone/deploy_rknn/board_ctl.sh --open                   # 启动并打开监控网页
  ./yolo_phone/deploy_rknn/board_ctl.sh status                   # 查看运行状态
  ./yolo_phone/deploy_rknn/board_ctl.sh logs -f                  # 实时查看板端日志
  ./yolo_phone/deploy_rknn/board_ctl.sh stop                     # 停止服务
  ./yolo_phone/deploy_rknn/board_ctl.sh start -- --conf 0.35     # 透传额外参数给 run_board.py
  BOARD_IP=192.168.2.5 ./yolo_phone/deploy_rknn/board_ctl.sh     # 临时覆盖板子 IP

默认连接环境变量:
  BOARD_USER=arc928    BOARD_IP=192.168.2.3    BOARD_DIR=taishanpi_board_app    BOARD_PORT=8080
EOF
}

shell_quote() {
  local s="${1-}"
  s="${s//\'/\'\\\'\'}"
  printf "'%s'" "$s"
}

remote_dir_sh() {
  if [[ "$BOARD_DIR" == /* ]]; then
    shell_quote "$BOARD_DIR"
  else
    printf '"$HOME"/%s' "$(shell_quote "$BOARD_DIR")"
  fi
}

check_ssh() {
  if ! ssh "${SSH_OPTS[@]}" "$BOARD_HOST" true >/dev/null 2>&1; then
    echo "[FAIL] 无法通过 SSH 免密连接到泰山派: ${BOARD_HOST}" >&2
    echo "排查建议:" >&2
    echo "  1. 确认泰山派已通电开机，且 USB 网卡网线连接正常；" >&2
    echo "  2. 确认 Mac 系统设置 -> 通用 -> 共享 -> 互联网共享已开启（bridge100 192.168.2.1 -> 192.168.2.3）；" >&2
    echo "  3. 若板子 IP 变更，可用 BOARD_IP=<新IP> $0 覆盖，或运行 ssh ${BOARD_HOST} 排查公钥登录。" >&2
    return 1
  fi
}

local_sha256() {
  if command -v shasum >/dev/null 2>&1; then
    shasum -a 256 "$LOCAL_BOARD_SCRIPT" | awk '{print $1}'
  else
    sha256sum "$LOCAL_BOARD_SCRIPT" | awk '{print $1}'
  fi
}

sync_remote_script() {
  local dir_sh
  dir_sh="$(remote_dir_sh)"
  local remote_dest="${BOARD_DIR}/board_service.sh"
  ssh "${SSH_OPTS[@]}" "$BOARD_HOST" "d=${dir_sh}; [ -d \"\$d\" ]" || {
    echo "[FAIL] 板端目录不存在: ${BOARD_DIR} (位于 ${BOARD_HOST})" >&2
    echo "       请先参考 deploy_rknn/README.md 打包并部署 taishanpi_board_app。" >&2
    return 1
  }
  scp -q -o ConnectTimeout=5 -o BatchMode=yes "$LOCAL_BOARD_SCRIPT" "${BOARD_HOST}:${remote_dest}"
  ssh "${SSH_OPTS[@]}" "$BOARD_HOST" "d=${dir_sh}; chmod +x \"\$d/board_service.sh\""
}

ensure_remote_script() {
  if [[ ! -f "$LOCAL_BOARD_SCRIPT" ]]; then
    echo "[FAIL] 缺少本地板端脚本: $LOCAL_BOARD_SCRIPT" >&2
    return 1
  fi
  local expected_sha
  expected_sha="$(local_sha256)"
  local dir_sh
  dir_sh="$(remote_dir_sh)"
  local remote_state
  remote_state="$(ssh "${SSH_OPTS[@]}" "$BOARD_HOST" "
    d=${dir_sh}
    if [ ! -d \"\$d\" ]; then
      echo MISSING_DIR
    elif [ ! -f \"\$d/board_service.sh\" ]; then
      echo MISSING_FILE
    else
      sha256sum \"\$d/board_service.sh\" | awk '{print \$1}'
    fi
  ")"
  case "$remote_state" in
    MISSING_DIR)
      echo "[FAIL] 板端目录不存在: ${BOARD_DIR} (位于 ${BOARD_HOST})" >&2
      return 1
      ;;
    MISSING_FILE)
      echo "[INFO] 首次同步 board_service.sh 到 ${BOARD_HOST}:${BOARD_DIR}/..."
      sync_remote_script
      ;;
    "$expected_sha")
      ssh "${SSH_OPTS[@]}" "$BOARD_HOST" "d=${dir_sh}; [ -x \"\$d/board_service.sh\" ] || chmod +x \"\$d/board_service.sh\""
      ;;
    *)
      echo "[INFO] 检测到 board_service.sh 更新，同步到 ${BOARD_HOST}:${BOARD_DIR}/..."
      sync_remote_script
      ;;
  esac
}

build_env_prefix() {
  local prefix=""
  local var
  for var in BOARD_SOURCE BOARD_WIDTH BOARD_HEIGHT BOARD_FPS BOARD_PORT BOARD_WEB_FPS BOARD_CV_THREADS BOARD_SHOW_POSE BOARD_START_TIMEOUT; do
    if [[ -n "${!var+x}" ]]; then
      prefix="${prefix}${var}=$(shell_quote "${!var}") "
    fi
  done
  printf '%s' "$prefix"
}

open_url() {
  local url="$1"
  if command -v open >/dev/null 2>&1; then
    open "$url"
  else
    echo "[INFO] 请在浏览器打开: $url"
  fi
}

run_start_or_restart() {
  local action="$1"
  shift

  local do_open=0
  local -a forward_args=()
  local seen_sep=0
  while (( $# > 0 )); do
    if (( seen_sep == 0 )) && [[ "$1" == "--open" ]]; then
      do_open=1
      shift
      continue
    fi
    if (( seen_sep == 0 )) && [[ "$1" == "--" ]]; then
      seen_sep=1
      shift
      continue
    fi
    forward_args+=("$1")
    shift
  done

  local effective_port="$BOARD_PORT"
  local i=0
  while (( i < ${#forward_args[@]} )); do
    case "${forward_args[$i]}" in
      --web-port=*)
        effective_port="${forward_args[$i]#--web-port=}"
        ;;
      --web-port)
        if (( i + 1 < ${#forward_args[@]} )); then
          effective_port="${forward_args[$((i + 1))]}"
          ((i++))
        fi
        ;;
    esac
    ((i++))
  done

  check_ssh
  ensure_remote_script

  local dir_sh env_prefix remote_cmd
  dir_sh="$(remote_dir_sh)"
  env_prefix="$(build_env_prefix)"
  remote_cmd="d=${dir_sh}; ${env_prefix}bash \"\$d/board_service.sh\" $(shell_quote "$action")"
  if (( ${#forward_args[@]} > 0 )); then
    local arg
    for arg in "${forward_args[@]}"; do
      remote_cmd="${remote_cmd} $(shell_quote "$arg")"
    done
  fi

  ssh "${SSH_OPTS[@]}" "$BOARD_HOST" "$remote_cmd"

  if (( do_open == 1 )) && [[ "$effective_port" =~ ^[0-9]+$ ]] && (( effective_port > 0 )); then
    open_url "http://${BOARD_IP}:${effective_port}"
  fi
}

run_simple_action() {
  local action="$1"
  shift
  check_ssh
  ensure_remote_script

  local dir_sh remote_cmd
  dir_sh="$(remote_dir_sh)"
  remote_cmd="d=${dir_sh}; bash \"\$d/board_service.sh\" $(shell_quote "$action")"
  if (( $# > 0 )); then
    local arg
    for arg in "$@"; do
      remote_cmd="${remote_cmd} $(shell_quote "$arg")"
    done
  fi

  local -a ssh_extra=()
  if [[ "$action" == "logs" ]]; then
    local arg
    if (( $# > 0 )); then
      for arg in "$@"; do
        if [[ "$arg" == "-f" || "$arg" == "--follow" ]] && [[ -t 0 ]]; then
          ssh_extra=(-t)
          break
        fi
      done
    fi
  fi

  local rc=0
  if (( ${#ssh_extra[@]} > 0 )); then
    ssh "${ssh_extra[@]}" "${SSH_OPTS[@]}" "$BOARD_HOST" "$remote_cmd" || rc=$?
  else
    ssh "${SSH_OPTS[@]}" "$BOARD_HOST" "$remote_cmd" || rc=$?
  fi
  return "$rc"
}

run_npu() {
  local mode="${1:-status}"
  case "$mode" in
    status|performance|ondemand)
      ;;
    *)
      echo "[FAIL] npu 仅支持 status | performance | ondemand，收到: $mode" >&2
      return 2
      ;;
  esac

  check_ssh
  local dir_sh
  dir_sh="$(remote_dir_sh)"
  local remote_cmd="d=${dir_sh}; bash \"\$d/tune_npu.sh\" $(shell_quote "$mode")"

  if [[ "$mode" == "status" ]]; then
    ssh "${SSH_OPTS[@]}" "$BOARD_HOST" "$remote_cmd"
  else
    if [[ -t 0 ]]; then
      ssh -t -o ConnectTimeout=4 "$BOARD_HOST" "$remote_cmd"
    else
      echo "[FAIL] 调整 NPU 调频器可能需要 sudo 密码，请在交互式终端运行或登录后执行:" >&2
      echo "       ssh -t ${BOARD_HOST} 'bash ~/taishanpi_board_app/tune_npu.sh ${mode}'" >&2
      return 1
    fi
  fi
}

main() {
  local subcmd="start"
  if (( $# > 0 )); then
    case "$1" in
      start|stop|restart|status|logs|open|sync|npu|help|-h|--help)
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
    start|restart)
      run_start_or_restart "$subcmd" "$@"
      ;;
    stop|status|logs)
      run_simple_action "$subcmd" "$@"
      ;;
    open)
      open_url "http://${BOARD_IP}:${BOARD_PORT}"
      ;;
    sync)
      if [[ ! -f "$LOCAL_BOARD_SCRIPT" ]]; then
        echo "[FAIL] 缺少本地板端脚本: $LOCAL_BOARD_SCRIPT" >&2
        return 1
      fi
      check_ssh
      sync_remote_script
      echo "[OK] 已同步 board_service.sh 到 ${BOARD_HOST}:${BOARD_DIR}/"
      ;;
    npu)
      run_npu "$@"
      ;;
    help|-h|--help)
      print_usage
      ;;
  esac
}

main "$@"
