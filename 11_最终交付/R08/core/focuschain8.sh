#!/usr/bin/env bash
set -eu
run8(){ echo "[START8] $(date +%T) $*"; flock R06/gpu.lock python -B -u "$@"; echo "[END8] $(date +%T) $*"; }
case "$1" in
 train) run8 R08/core/focustrain8.py focusA
        run8 R08/core/focusdev8.py focusA full ;;
 fine)  run8 R08/core/micro8.py microGrid hi
        run8 R08/core/micro8.py boundGrid bound
        run8 R08/core/microscan8.py devMicro microGrid boundGrid ;;
 *) exit 2;;
esac

