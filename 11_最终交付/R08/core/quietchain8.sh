#!/usr/bin/env bash
set -eu
run8(){ echo "[START8] $(date +%T) $*"; flock R06/gpu.lock python -B -u "$@"; echo "[END8] $(date +%T) $*"; }
run8 R08/core/quietmem8.py mentorQuiet
run8 R08/core/trymem8.py mentorQuiet cold,proxy normal alias wrong aliaswrong free script

