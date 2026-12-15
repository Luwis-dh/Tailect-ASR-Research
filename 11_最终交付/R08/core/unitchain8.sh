#!/usr/bin/env bash
set -eu
run8(){ echo "[START8] $(date +%T) $*"; flock R06/gpu.lock python -B -u "$@"; echo "[END8] $(date +%T) $*"; }
case "$1" in
 early|all|joined|late)
  test -s /dev/shm/r08/unit8-refs.pt
  run8 R08/core/unittrain8.py "unit$1" "$1"
  run8 R08/core/uniteval8.py "gridB,unit$1" proxy cold dev old ;;
 strict)
  run8 R08/core/strictmem8.py mentorB
  run8 R08/core/trymem8.py mentorB proxy,cold normal alias wrong aliaswrong free script ;;
 actual)
  run8 R08/core/strictmem8.py mentorReal --alias 0
  run8 R08/core/trymem8.py mentorReal proxy,cold normal alias wrong free script ;;
 *)exit 1;;
esac

