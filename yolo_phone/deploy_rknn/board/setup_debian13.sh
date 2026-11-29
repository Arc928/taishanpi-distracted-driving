#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VENV_DIR="${SCRIPT_DIR}/.venv_board"
RKNN_VER="${RKNN_VER:-2.3.2}"
WHEEL_ARG="${1:-}"

export PATH="$HOME/.local/bin:$HOME/.cargo/bin:$PATH"

echo "=== TaishanPi RK3566 Debian 13 / Armbian Board Setup ==="
ARCH="$(uname -m)"
if [[ "$ARCH" != "aarch64" ]]; then
  echo "[FAIL] Expected aarch64 on TaishanPi, got $ARCH"
  exit 1
fi

if ! ls /dev/rknpu* >/dev/null 2>&1 && ! grep -ql 'DRIVER=RKNPU' /sys/class/drm/*/device/uevent 2>/dev/null; then
  echo "[FAIL] Neither /dev/rknpu nor DRM DRIVER=RKNPU found. Run ./check_board.sh and verify BSP kernel NPU driver first."
  exit 1
fi

if [[ ! -e /usr/lib/librknnrt.so && ! -e /usr/lib/aarch64-linux-gnu/librknnrt.so ]]; then
  echo "[FAIL] librknnrt.so missing in /usr/lib/. Install matching librknnrt.so v${RKNN_VER} first."
  exit 1
fi

if ! command -v uv >/dev/null 2>&1; then
  echo "[INFO] Installing uv..."
  curl -LsSf https://astral.sh/uv/install.sh | sh
  export PATH="$HOME/.local/bin:$HOME/.cargo/bin:$PATH"
fi

echo "[INFO] Creating isolated Python 3.12 environment at ${VENV_DIR} (isolated from system Python)..."
uv venv --python 3.12 "$VENV_DIR"

if [[ -n "$WHEEL_ARG" ]]; then
  echo "[INFO] Installing local wheel ${WHEEL_ARG}..."
  uv pip install --python "${VENV_DIR}/bin/python" "setuptools<82" "numpy<2" "opencv-python-headless<4.12" "$WHEEL_ARG"
else
  echo "[INFO] Installing rknn-toolkit-lite2==${RKNN_VER} from PyPI..."
  uv pip install --python "${VENV_DIR}/bin/python" "setuptools<82" "numpy<2" "opencv-python-headless<4.12" "rknn-toolkit-lite2==${RKNN_VER}"
fi

echo "[INFO] Verifying RKNNLite runtime import..."
"${VENV_DIR}/bin/python" -c "from rknnlite.api import RKNNLite; import cv2, numpy; print('Board env OK | numpy:', numpy.__version__, '| cv2:', cv2.__version__)"

echo ""
echo "[OK] TaishanPi environment ready!"
echo "Place phone_v1_rk3566_i8.rknn and yolo11n_pose_rk3566_i8.rknn into ${SCRIPT_DIR}/models/ and run:"
echo "  ${VENV_DIR}/bin/python ${SCRIPT_DIR}/run_board.py --source 0 --web-port 8080"
