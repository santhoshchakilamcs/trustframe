#!/usr/bin/env bash
# Opens the obesity walkthrough in Jupyter Lab with the playground's Python (trustframe, polars, duckdb installed).
set -e
cd "$(dirname "$0")"
VENV="$(cd ../playground/.venv && pwd)"
PY="$VENV/bin/python"
"$PY" -c "import jupyterlab, ipykernel" 2>/dev/null || "$PY" -m pip install -q jupyterlab ipykernel
# Register this venv as a kernel called "trustframe" (only inside the venv, not system-wide).
"$PY" -m ipykernel install --prefix "$VENV" --name trustframe --display-name "Python (trustframe)" >/dev/null
export PATH="$VENV/bin:$PATH"
export JUPYTER_PATH="$VENV/share/jupyter"
exec "$PY" -m jupyterlab obesity_with_trustframe.ipynb
