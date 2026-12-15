#!/usr/bin/env bash
# Invoke from the project root using task8.sh NAME bash R08/core/sequence8.sh STAGE.
set -euo pipefail
source env.sh
export PYTHONPATH="$PWD/R08/core:$PYTHONPATH"
piece(){
 echo "[START] $(date -Is)" "$@"
 flock R06/gpu.lock python -uB "R08/core/$@"
 echo "[DONE] $(date -Is)" "$@"
}
case "$1" in
proxy)
 piece practice8.py cut
 piece native8.py practice mine
 piece tapes8.py hearA practice mine
 ;;
cluster)
 test "$(cat R08/logs/ctc2.rc)" = 0
 piece tapes8.py hearB learn augment dev lock coldref cold fresh foil reserve practice mine
 CUDA_VISIBLE_DEVICES='' python -uB R08/core/tapes8.py align hearB
 piece episode8.py hearB pairB --steps 4000
 piece gauges8.py pairB-500 pairB-2000 pairB
 ;;
*) exit 4 ;;
esac

