#!/bin/bash
set -euo pipefail
source env.sh
test "$(hostname)" = autodl-container-d9d74196c3-fc583f1c
test "$PWD" = /root/autodl-tmp/tt_asr_R01
test ! -e R07/selection.lock
sha256sum --quiet -c R07/panel/lock7.sha256
sha256sum --quiet -c R07/panel/cold7.sha256
(cd R07/auto; find -L . -type f ! -path '*/__pycache__/*' -print0 | LC_ALL=C sort -z | xargs -0 sha256sum) >R07/release7.sha256
sha256sum R07/panel/{cold7,lock7}.sha256 R07/freeze7.txt R07/selection7.json R07/{batch7.sh,bench7.py,compare7.py,register7.py,suite7.py,speed7.py} R07/{cold,coldold}.bank.json R07/release7.sha256 >R07/selection.lock
sha256sum R07/selection.lock
date
