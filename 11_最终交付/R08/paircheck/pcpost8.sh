#!/usr/bin/env bash
# Post-processing only. Never starts a GPU job. Run after successful isolated-clip encoding.
set -eo pipefail
pos="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
test "$(basename "$pos")" = paircheck
cd "$pos/../.."
source env.sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$PWD/R08/core:${PYTHONPATH:-}"
cd "$pos"
umask 077
sha256sum -c --quiet statslock.sha256
test -f private_isolated.npz
test -f private_inside.npz
test -f private_spectrum.npz
echo '[START] post-processing only'
python -uB pcvalid8.py
python -uB pcscore8.py cut trim
python -uB pcstats8.py cut trim
python -uB pclength8.py cut trim
python -uB pchybrid8.py cut trim
python -uB pcbias8.py cut trim
python -uB pcbstat8.py cut trim
echo '[FINISHED] post-processing only'
