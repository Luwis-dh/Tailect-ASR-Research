#!/usr/bin/env bash
# Evaluate one fixed checkpoint on the historical proxy and previously opened diagnostic sets.
set -eo pipefail
umask 077
test "$(pwd -P)" = /root/autodl-tmp/tt_asr_R01
source env.sh
export CUDA_VISIBLE_DEVICES='' MKL_NUM_THREADS=3 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=3 NUMBA_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1
a=R08/rival/grid8
name="$1"
[[ "$name" =~ ^grid[AB]$ ]]
test -f "$a/$name.pt"
test ! -e "$a/$name.eval.log"
(
 set -e
 for part in proxy cold dev old
 do
   python -u -B "$a/gridscore8.py" "$name" "$part" --reverse
   python -u -B "$a/gridjudge8.py" "$name" "$part"
   if test -f "/dev/shm/r08/meta8.manyA.$part.npz"
   then python -u -B "$a/gridjudge8.py" "$name" "$part" --ref manyA
   fi
 done
 echo '[DONE] all'
) >"$a/$name.eval.log" 2>&1
printf '0\n' >"$a/$name.eval.rc"
