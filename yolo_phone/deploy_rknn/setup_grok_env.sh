#!/usr/bin/env bash
set -euo pipefail

echo "=== Grok Bot Linux x86_64 RKNN-Toolkit2 Environment Check & Setup ==="
ARCH="$(uname -m)"
echo "Arch: $ARCH"
uname -a
free -h || true
python3 --version || true

if [[ "$ARCH" != "x86_64" ]]; then
  echo "[FAIL] rknn-toolkit2 only supports Linux x86_64 (current: $ARCH)."
  exit 1
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VENV_DIR="${SCRIPT_DIR}/.venv_rknn"
RKNN_VER="${RKNN_VER:-2.3.2}"

if ! command -v uv >/dev/null 2>&1; then
  echo "[INFO] uv not found, installing uv..."
  curl -LsSf https://astral.sh/uv/install.sh | sh
  export PATH="$HOME/.local/bin:$HOME/.cargo/bin:$PATH"
fi

TARGET_PY=""
for cand in python3.12 python3.11 python3.10; do
  if command -v "$cand" >/dev/null 2>&1; then
    TARGET_PY="$cand"
    break
  fi
done

if [[ -n "$TARGET_PY" ]]; then
  echo "[INFO] Using system $TARGET_PY to create ${VENV_DIR}"
  uv venv --python "$TARGET_PY" "$VENV_DIR"
else
  echo "[WARN] System python3.10-3.12 not found (Debian/Ubuntu may have 3.13); fetching Python 3.12 via uv..."
  uv venv --python 3.12 "$VENV_DIR"
fi

echo "[INFO] Installing rknn-toolkit2==${RKNN_VER} and pinned dependencies..."
uv pip install --python "${VENV_DIR}/bin/python" \
  "setuptools<82" \
  "numpy<2" \
  "onnx>=1.16.1,<1.19.0" \
  "onnxruntime>=1.16,<1.21" \
  "opencv-python-headless<4.12" \
  "rknn-toolkit2==${RKNN_VER}"

echo "[INFO] Verifying installation..."
"${VENV_DIR}/bin/python" -c "from rknn.api import RKNN; import cv2, numpy, onnx; print('RKNN OK | numpy:', numpy.__version__, '| onnx:', onnx.__version__)"

echo ""
echo "[OK] Ready! Next run:"
echo "  ${VENV_DIR}/bin/python ${SCRIPT_DIR}/convert_rknn.py --target rk3566"
