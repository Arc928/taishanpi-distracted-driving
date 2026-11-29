#!/usr/bin/env bash
set -euo pipefail

ACTION="${1:-status}"

NPU_DIR=""
for cand in /sys/class/devfreq/*fde40000* /sys/class/devfreq/*npu*; do
  if [[ -d "$cand" ]]; then
    NPU_DIR="$cand"
    break
  fi
done

if [[ -z "$NPU_DIR" ]]; then
  echo "[FAIL] No RK3566 NPU devfreq node found under /sys/class/devfreq/"
  exit 1
fi

write_sysfs() {
  local target="$1"
  local val="$2"
  if [[ -w "$target" ]]; then
    printf '%s' "$val" > "$target"
  else
    printf '%s' "$val" | sudo tee "$target" >/dev/null
  fi
}

print_status() {
  echo "=== RK3566 NPU Devfreq & Thermal ==="
  echo "Node:       $NPU_DIR"
  echo "Governor:   $(cat "$NPU_DIR/governor" 2>/dev/null || echo unknown)"
  echo "Available:  $(cat "$NPU_DIR/available_governors" 2>/dev/null || echo unknown)"
  local cur_hz
  cur_hz="$(cat "$NPU_DIR/cur_freq" 2>/dev/null || echo 0)"
  echo "Cur Freq:   $((cur_hz / 1000000)) MHz ($cur_hz Hz)"
  echo "Freq Table: $(cat "$NPU_DIR/available_frequencies" 2>/dev/null || echo unknown)"
  for tz in /sys/class/thermal/thermal_zone*; do
    if [[ -r "$tz/type" && -r "$tz/temp" ]]; then
      local t_mc
      t_mc="$(cat "$tz/temp")"
      echo "Thermal $(cat "$tz/type"): $((t_mc / 1000))°C ($t_mc)"
    fi
  done
}

case "$ACTION" in
  status)
    print_status
    ;;
  performance)
    write_sysfs "$NPU_DIR/governor" "performance"
    print_status
    ;;
  ondemand)
    AVAIL="$(cat "$NPU_DIR/available_governors" 2>/dev/null || true)"
    if grep -qw "rknpu_ondemand" <<<"$AVAIL"; then
      write_sysfs "$NPU_DIR/governor" "rknpu_ondemand"
    elif grep -qw "simple_ondemand" <<<"$AVAIL"; then
      write_sysfs "$NPU_DIR/governor" "simple_ondemand"
    else
      echo "[FAIL] Neither rknpu_ondemand nor simple_ondemand available in: $AVAIL"
      exit 1
    fi
    print_status
    ;;
  *)
    echo "Usage: $0 [status|performance|ondemand]"
    exit 2
    ;;
esac
