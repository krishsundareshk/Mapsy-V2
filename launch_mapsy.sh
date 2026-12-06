#!/usr/bin/env bash
set -e
cd /home/krish/Projects/MAPSY

# If already running, just open the browser tab
if ss -tln | grep -q ":8000 "; then
  xdg-open "http://127.0.0.1:8000" >/dev/null 2>&1 &
  exit 0
fi

# Start Evaluation Dashboard (:8001) and track its PID for clean auto-shutdown
EVAL_PID=""
if ! ss -tln | grep -q ":8001 "; then
  nohup .venv/bin/python -m uvicorn eval.dashboard:app --host 127.0.0.1 --port 8001 > /tmp/mapsy_eval.log 2>&1 &
  EVAL_PID=$!
fi

# Start MAPSY Studio (:8000) with auto-shutdown when the browser tab closes
MAPSY_AUTO_SHUTDOWN=1 MAPSY_EVAL_PID="$EVAL_PID" \
  nohup .venv/bin/python -m uvicorn mapsy.app:app --host 127.0.0.1 --port 8000 > /tmp/mapsy_app.log 2>&1 &

# Wait for :8000 to listen, then open browser
for _ in 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15; do
  if ss -tln | grep -q ":8000 "; then break; fi
  sleep 0.4
done

xdg-open "http://127.0.0.1:8000" >/dev/null 2>&1 &
