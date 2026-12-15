#!/usr/bin/env bash
set -eo pipefail
ROOT="$(cd "$(dirname "$0")" && pwd)"
export PYTHONPATH="$ROOT:${PYTHONPATH:-}"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
export PYTHONUTF8=1 PYTHONIOENCODING=UTF-8
umask 077
if [[ -x "$ROOT/runtime/bin/python" ]]; then PY="$ROOT/runtime/bin/python"; else PY=python; fi
exec "$PY" -u "$ROOT/transcribe.py" "$@"
