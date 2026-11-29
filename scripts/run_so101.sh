#!/bin/bash
# Run the Praxis-1 SO-101 client (demo/so101/so101_client.py of praxis-1-oss)
# through client/so101_stream_client.py: camera reconnects and the dashboard badge.
#
#   ./scripts/run_so101.sh --measure-grip
#   ./scripts/run_so101.sh --dry-run --prompt "Pick up the black cube and put it in the orange box."
#   FAST=1 GRIP_CLOSED=1.4 GRIP_OPEN=42.1 ./scripts/run_so101.sh \
#       --prompt "Pick up the black cube and put it in the orange box." \
#       --max-relative-target 10 --ui-port 8780
#
# Settings (environment):
#   PRAXIS_URL   policy server session URL     (ws://127.0.0.1:8000/api/v1/session)
#   ROBOT_PORT   follower serial port          (/dev/ttyACM0; prefer /dev/serial/by-id/...)
#   ROBOT_ID     LeRobot calibration id        (so101_follower)
#   TOP_CAM      exterior camera: a /dev path, an http(s) MJPEG URL or an OpenCV index
#   WRIST_CAM    wrist camera, the same forms; empty = a 1-view session
#   FAST=1       2 Euler steps, no video guidance (~0.5 s per chunk on Thor)
#   GRIP_CLOSED / GRIP_OPEN   readings of --measure-grip (training medians 1.4 / 42.1)
# Extra flags pass through to so101_client.py.
set -euo pipefail
HERE=$(cd "$(dirname "$0")/.." && pwd)
PRAXIS_DIR=${PRAXIS_DIR:-$HOME/praxis-1-oss}
TOP_CAM=${TOP_CAM:-/dev/video0}
WRIST_CAM=${WRIST_CAM-/dev/video2}

cam_json() {  # a LeRobot OpenCV camera config: 640x480 @ 30, MJPG for V4L2 devices
  local src=$1 extra=""
  case "$src" in /dev/*) extra=', "fourcc": "MJPG"' ;; esac
  if [[ "$src" =~ ^[0-9]+$ ]]; then src_json=$src; else src_json="\"$src\""; fi
  echo "{\"type\": \"opencv\", \"index_or_path\": $src_json, \"width\": 640, \"height\": 480, \"fps\": 30$extra}"
}

CAMS="{\"top\": $(cam_json "$TOP_CAM")"
VIEWS=(--exterior-cam top)
if [ -n "$WRIST_CAM" ]; then
  CAMS="$CAMS, \"wrist\": $(cam_json "$WRIST_CAM")"
  VIEWS+=(--wrist-cam wrist)
fi
CAMS="$CAMS}"
EXTRA=()
if [ -n "${FAST:-}" ]; then EXTRA+=(--session '{"num_steps": 2, "cfg_video_scale": 1.0}'); fi
echo "[run_so101] top: $TOP_CAM  wrist: ${WRIST_CAM:-none}  fast: ${FAST:-no}"

cd "$PRAXIS_DIR"
export PRAXIS_DIR
exec .venv-client/bin/python "$HERE/client/so101_stream_client.py" \
  --url "${PRAXIS_URL:-ws://127.0.0.1:8000/api/v1/session}" \
  --robot-port "${ROBOT_PORT:-/dev/ttyACM0}" \
  --robot-id "${ROBOT_ID:-so101_follower}" \
  --cameras "$CAMS" "${VIEWS[@]}" \
  --grip-closed "${GRIP_CLOSED:-1.4}" --grip-open "${GRIP_OPEN:-42.1}" \
  ${EXTRA[@]+"${EXTRA[@]}"} "$@"
