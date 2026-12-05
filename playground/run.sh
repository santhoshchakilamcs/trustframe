#!/usr/bin/env bash
# Starts the trustframe playground at http://127.0.0.1:8000
# First run creates .venv here and installs trustframe from the parent folder (editable) plus the playground's needs.
set -euo pipefail
cd "$(dirname "$0")"
if ! command -v uv >/dev/null 2>&1; then
  echo "uv is required: https://docs.astral.sh/uv/getting-started/installation/" >&2
  exit 1
fi
if [ ! -d .venv ]; then
  uv venv -q .venv
fi
uv pip install -q --python .venv/bin/python -r requirements.txt -e ..
# Use $PORT if given, otherwise the first free port from 8000 up (8000 is often taken by another app).
PORT="${PORT:-}"
if [ -z "$PORT" ]; then
  for p in $(seq 8000 8050); do
    if ! lsof -nP -iTCP:"$p" -sTCP:LISTEN >/dev/null 2>&1; then PORT=$p; break; fi
  done
fi
echo ""
echo "  trustframe playground is starting at:  http://127.0.0.1:$PORT"
echo "  (Ctrl+C to stop)"
echo ""
exec .venv/bin/python -m uvicorn app:app --reload --reload-dir . --reload-dir ../src --port "$PORT"
