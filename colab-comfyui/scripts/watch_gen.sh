#!/bin/bash
# Detached launcher + keepalive watcher for run_comfy.py on Colab.
# Usage (single-line SSH call):
#   colab ssh -s comfy -- bash /content/watch_gen.sh [extra args for run_comfy.py...]

set -u
RUNNER="${RUNNER:-/content/run_comfy.py}"
PIDFILE="${PIDFILE:-/content/run_comfy.pid}"
LOG="${GEN_LOG:-/content/gen.log}"
COMFY_LOG="${COMFY_LOG:-/content/comfy.log}"
INTERVAL="${TICK_SECONDS:-10}"
MAX_TICKS="${MAX_TICKS:-180}"

PID=""
if [ -f "$PIDFILE" ]; then
  CANDIDATE=$(cat "$PIDFILE" 2>/dev/null || true)
  if [ -n "$CANDIDATE" ] && kill -0 "$CANDIDATE" 2>/dev/null; then
    PID="$CANDIDATE"
    echo "ALREADY_RUNNING $PID"
  fi
fi

if [ -z "$PID" ]; then
  nohup python "$RUNNER" "$@" </dev/null > "$LOG" 2>&1 &
  PID=$!
  echo "$PID" > "$PIDFILE"
  echo "LAUNCHED $PID"
fi

for i in $(seq 1 "$MAX_TICKS"); do
  if grep -qE "^(FILE:|PREVIEW_READY)" "$LOG" 2>/dev/null; then
    echo "=== DONE ==="
    cat "$LOG"
    ls -lh /content/ComfyUI/output 2>/dev/null || true
    exit 0
  fi
  if ! kill -0 "$PID" 2>/dev/null; then
    if grep -qE "^(FILE:|PREVIEW_READY)" "$LOG" 2>/dev/null; then
      echo "=== DONE ==="
      cat "$LOG"
      ls -lh /content/ComfyUI/output 2>/dev/null || true
      exit 0
    fi
    echo "=== EXITED_EARLY ==="
    cat "$LOG" 2>/dev/null || true
    echo "=== comfy.log tail ==="
    tail -n 30 "$COMFY_LOG" 2>/dev/null || true
    exit 1
  fi
  echo "tick $i | $(tail -n 1 "$LOG" 2>/dev/null)"
  sleep "$INTERVAL"
done

echo "=== TIMEOUT ==="
cat "$LOG" 2>/dev/null || true
exit 2
