#!/usr/bin/env bash
set -eo pipefail
D="$(cd "$(dirname "$0")" && pwd)"
export PYTHONPATH="$D:$D/.." PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 PYTHONUTF8=1 PYTHONIOENCODING=UTF-8
umask 077
PY="$D/../runtime/bin/python"
if [[ ! -x "$PY" ]]; then PY=python; fi
test -f "$D/model/model.safetensors"
test -f "$D/engine.py"
ENTRY=transcribe.py
if [[ "$1" == --session ]]; then ENTRY=session.py; shift; fi
exec "$PY" -B -u "$D/$ENTRY" "$@"
