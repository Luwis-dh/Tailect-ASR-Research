#!/bin/bash
set -euo pipefail
source env.sh
test "$(hostname)" = autodl-container-d9d74196c3-fc583f1c
test "$PWD" = /root/autodl-tmp/tt_asr_R01
sha256sum --quiet -c R07/selection.lock
OUT=/dev/shm/r07/standalone
test ! -e "$OUT"
mkdir -m 700 "$OUT"
cp -aL R07/auto/. "$OUT/"
(cd "$OUT" && sha256sum -c --quiet /root/autodl-tmp/tt_asr_R01/R07/release7.sha256)
du -sb "$OUT"
unset PYTHONPATH
flock R06/gpu.lock python -I -uB R07/recovery7.py "$OUT"
