#!/usr/bin/env bash
set -euo pipefail
run8(){ echo "[START8] $(date +%T) $*"; flock R06/gpu.lock python -B -u "$@"; echo "[END8] $(date +%T) $*"; }
case "$1" in
 prepare)
  run8 R08/core/ssltape8.py question 0 14
  run8 R08/core/ssltape8.py question
  run8 R08/core/ssltape8.py demo 0 6
  run8 R08/core/ssltape8.py demo
  ;;
 run)
  run8 R08/core/ssltrain8.py speechGrid single
  run8 R08/core/ssltrain8.py dualGrid dual
  run8 R08/core/sslecho8.py devDual speechGrid dualGrid ;;
 full)
  bash R08/core/sslchain8.sh prepare
  bash R08/core/sslchain8.sh run ;;
 *)exit 1;;
esac

