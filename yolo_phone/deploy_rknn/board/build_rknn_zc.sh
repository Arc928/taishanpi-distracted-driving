#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CSRC_DIR="${SCRIPT_DIR}/csrc"
OUT_SO="${SCRIPT_DIR}/librknn_zc.so"

if [[ "$(uname -s)" != "Linux" || "$(uname -m)" != "aarch64" ]]; then
  echo "[FAIL] build_rknn_zc.sh is intended for TaishanPi Linux aarch64, got $(uname -s) $(uname -m)"
  exit 1
fi

if ! command -v gcc >/dev/null 2>&1; then
  echo "[FAIL] gcc not found. Install gcc first (e.g. sudo apt-get install -y gcc)."
  exit 1
fi

if [[ ! -f "${CSRC_DIR}/rknn_api.h" || ! -f "${CSRC_DIR}/rknn_zc.c" ]]; then
  echo "[FAIL] Missing C sources under ${CSRC_DIR}"
  exit 1
fi

echo "[INFO] Compiling ${OUT_SO}..."
gcc -O3 -std=c99 -fPIC -shared -Wall -Wextra \
  -I"${CSRC_DIR}" \
  "${CSRC_DIR}/rknn_zc.c" \
  -lrknnrt -lm \
  -o "${OUT_SO}"

PY_BIN="${SCRIPT_DIR}/.venv_board/bin/python"
if [[ ! -x "$PY_BIN" ]]; then
  PY_BIN="python3"
fi

"$PY_BIN" -c "
import ctypes
lib = ctypes.CDLL('${OUT_SO}')
lib.rknn_zc_last_error.restype = ctypes.c_char_p
print('[OK] Loaded librknn_zc.so:', '${OUT_SO}')
"
