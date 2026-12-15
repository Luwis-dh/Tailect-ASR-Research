#!/usr/bin/env bash
set -eo pipefail
cd /root/autodl-tmp/tt_asr_R01
[[ "$(hostname)" == autodl-container-d9d74196c3-fc583f1c ]]
umask 077
name="$1";shift
[[ "$name" =~ ^R02_[A-Za-z0-9_]+$ && ! -e state/$name.pid && ! -e logs/$name.log ]]
set -C
nohup setsid bash -c '
name=$1;shift
echo $$ >"state/$name.pid"
trap '\''echo $? >"state/$name.rc"'\'' EXIT
set -eo pipefail
source env.sh
"$@"
' run "$name" "$@" </dev/null >"logs/$name.log" 2>&1 &
sleep 0.5
cat "state/$name.pid"
