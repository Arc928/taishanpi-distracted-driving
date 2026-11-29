#!/usr/bin/env bash
set -u

echo "=== TaishanPi RK3566 NPU & Debian 13 Environment Check ==="
echo "--- Kernel & Arch ---"
uname -a
echo "Arch: $(uname -m)"

if [[ -f /etc/os-release ]]; then
  echo "--- OS ---"
  grep -E '^(PRETTY_NAME|VERSION_CODENAME|ID)=' /etc/os-release || true
fi

echo "--- Python ---"
if command -v python3 >/dev/null 2>&1; then
  PY_VER="$(python3 -V 2>&1)"
  echo "$PY_VER"
  if python3 -c "import sys; raise SystemExit(0 if sys.version_info[:2] > (3, 12) else 1)" 2>/dev/null; then
    echo "[WARN] System Python is > 3.12; rknn-toolkit-lite2 wheels only support up to 3.12."
    echo "       Run ./setup_debian13.sh to create an isolated Python 3.12 .venv_board."
  fi
else
  echo "[WARN] python3 not found in PATH"
fi

echo "--- RKNPU Device ---"
DRM_RKNPU_NODE=""
for uev in /sys/class/drm/renderD*/device/uevent; do
  if [[ -r "$uev" ]] && grep -q 'DRIVER=RKNPU' "$uev" 2>/dev/null; then
    DRM_RKNPU_NODE="/dev/dri/$(basename "$(dirname "$(dirname "$uev")")")"
    break
  fi
done
if ls /dev/rknpu* >/dev/null 2>&1; then
  ls -l /dev/rknpu*
  echo "[OK] /dev/rknpu device node present"
elif [[ -n "$DRM_RKNPU_NODE" ]]; then
  ls -l "$DRM_RKNPU_NODE"
  echo "[OK] RKNPU DRM node present ($DRM_RKNPU_NODE)"
else
  echo "[FAIL] Neither /dev/rknpu nor DRM DRIVER=RKNPU found! Check whether this kernel is a Rockchip BSP kernel (4.19/5.10/6.1) vs mainline Linux."
fi

echo "--- Kernel RKNPU Version ---"
if [[ -r /sys/kernel/debug/rknpu/version ]]; then
  cat /sys/kernel/debug/rknpu/version
else
  dmesg 2>/dev/null | grep -i rknpu | tail -n 10 || echo "(need sudo for debugfs/dmesg)"
fi

echo "--- librknnrt.so ---"
FOUND_LIB=""
for p in /usr/lib/librknnrt.so /usr/lib/aarch64-linux-gnu/librknnrt.so /usr/local/lib/librknnrt.so; do
  if [[ -e "$p" ]]; then
    FOUND_LIB="$p"
    echo "[OK] Found $p"
    strings "$p" | grep -i "librknnrt version" || true
  fi
done
if [[ -z "$FOUND_LIB" ]]; then
  echo "[FAIL] librknnrt.so not found in /usr/lib or /usr/lib/aarch64-linux-gnu!"
  echo "       Copy aarch64 librknnrt.so (v2.3.2 matching rknn-toolkit2) to /usr/lib/librknnrt.so."
fi

echo "--- Video Devices ---"
ls -l /dev/video* 2>/dev/null || echo "[WARN] No /dev/video* camera devices detected"
