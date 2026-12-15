#!/usr/bin/env bash
# Run from the bound project root. Keep the private job log and status after exit.
set -euo pipefail
test "$(hostname)" = autodl-container-d9d74196c3-fc583f1c
test "$(pwd)" = /root/autodl-tmp/tt_asr_R01
source env.sh
name=$1; shift
[[ "$name" =~ ^[a-zA-Z0-9_.-]+$ ]]
log=R08/logs/$name
mkdir -p R08/logs /dev/shm/r08
set -C
exec >"$log.log" 2>&1
set +C
echo $$ > "$log.pid"
stamp(){ date '+%F %T %z'; nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader; df -h . /dev/shm; }
end(){ local x=$?; echo "[EXIT] $x"; echo "$x" > "$log.rc"; stamp; }
trap end EXIT
echo "[START] $name" "$@"; stamp
export PYTHONPATH="$PWD/R08/core:$PYTHONPATH"
export MKL_NUM_THREADS=2
case "$1" in
  cpu) shift; CUDA_VISIBLE_DEVICES='' python -B -u "$@" ;;
  bash) shift; bash "$@" ;;
  *) flock R06/gpu.lock python -B -u "$@" ;;
esac
echo "[DONE] $name"

