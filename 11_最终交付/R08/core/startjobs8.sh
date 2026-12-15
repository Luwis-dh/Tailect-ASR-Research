#!/usr/bin/env bash
# Entrypoint inside task8.sh's 'bash' lane. Individual tasks queue on the shared resource.
set -euo pipefail
umask 077
export PYTHONPATH="$PWD/R08/core:$PYTHONPATH"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=2 OMP_NUM_THREADS=2 NUMEXPR_NUM_THREADS=1
python -B -u R08/core/orchestrate8.py "$@"

