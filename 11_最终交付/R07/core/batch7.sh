#!/bin/bash
# Independent inference per panel releases the shared service lock between runs.
set -euo pipefail
test "$(hostname)" = autodl-container-d9d74196c3-fc583f1c
test "$(pwd)" = /root/autodl-tmp/tt_asr_R01
source env.sh
sha256sum --quiet -c R07/panel/lock7.sha256
sha256sum --quiet -c R07/panel/cold7.sha256
if [ "$1" != history ];then (cd R07/auto && sha256sum --quiet -c ../release7.sha256);fi
run7(){
 date '+%F %T %z'; echo "$@"
 nvidia-smi --query-gpu=timestamp,memory.used,utilization.gpu --format=csv
 flock R06/gpu.lock python -uB "R07/$@"
}
case "$1" in
history)
 run7 bench7.py R06 six fresh
 run7 bench7.py R06 six foil
 run7 bench7.py tutor tutor fresh
 run7 bench7.py tutor tutor foil
 ;;
primary)
 run7 suite7.py primary fresh
 run7 suite7.py primary foil cold coldold
 run7 suite7.py primary reserve transfer general
 run7 speed7.py
 ;;
challenge)
 run7 suite7.py wrong fresh
 run7 suite7.py wrong foil cold coldold diag reserve
 run7 suite7.py empty diag
 ;;
esac
date '+%F %T %z'
