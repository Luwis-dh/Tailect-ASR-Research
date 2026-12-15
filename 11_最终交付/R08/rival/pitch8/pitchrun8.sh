#!/usr/bin/env bash
set -eo pipefail
umask 077
test "$(pwd -P)" = /root/autodl-tmp/tt_asr_R01
source env.sh
export CUDA_VISIBLE_DEVICES='' MKL_NUM_THREADS=3 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=3 NUMBA_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1
a=R08/rival/pitch8
key="$1"
shift
[[ "$key" =~ ^[a-zA-Z0-9_]+$ ]]
[[ "$1" =~ ^[a-zA-Z0-9_]+\.py$ ]]
test ! -e "$a/$key.log"
pythonfile="$1"
shift
(
 set +e
 python -u -B "$a/$pythonfile" "$@"
 rc=$?
 printf '%s\n' "$rc" >"$a/$key.rc"
 exit "$rc"
) >"$a/$key.log" 2>&1
