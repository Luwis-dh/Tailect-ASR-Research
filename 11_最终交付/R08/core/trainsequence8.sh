#!/usr/bin/env bash
# A separate GPU lock per operation allows an already queued local request through.
set -eu
cd /root/autodl-tmp/tt_asr_R01
run8(){ echo "[START8] $(date +%T) $*"; flock R06/gpu.lock python -B -u "$@"; echo "[END8] $(date +%T) $*"; }
case "$1" in
 initial)
  run8 R08/core/pack8.py 16384
  run8 R08/core/trainmem8.py mentorA --pause 400
  run8 R08/core/trymem8.py mentorA-400 cold,proxy normal alias ;;
 extra)
  run8 R08/core/trainmem8.py mentorA
  run8 R08/core/trymem8.py mentorA proxy,cold normal alias wrong aliaswrong ;;
 *)exit 2;;
esac
