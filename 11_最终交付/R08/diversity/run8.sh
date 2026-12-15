#!/usr/bin/env bash
set -euo pipefail
umask 077
test "$(hostname)" = autodl-container-d9d74196c3-fc583f1c
test "$PWD" = /root/autodl-tmp/tt_asr_R01
source env.sh
export PYTHONPATH="$PWD/R08/core:${PYTHONPATH:-}" MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2
test -s R08/diversity/preflight8.json
stage8() {
 echo "[START8] $*"
 flock R06/gpu.lock python -B -u "$@"
 echo "[END8] $*"
}
for arm in tiny middle fixed; do
 if [[ ${1:-all} == all || ${1:-all} == "$arm" ]];then
  stage8 R08/diversity/cohort8.py "$arm"
 fi
done
if [[ ${1:-all} == all || ${1:-all} == sweep ]];then
 stage8 R08/diversity/sweep8.py
fi
case "${1:-all}" in all|tiny|middle|fixed|sweep) ;; *) exit 61 ;; esac
