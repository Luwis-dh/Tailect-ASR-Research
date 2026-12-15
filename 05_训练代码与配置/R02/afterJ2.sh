#!/bin/bash
set -eo pipefail
source env.sh
# Never start a duplicate: this queued job requires the first process to have exited successfully.
while ! test -s state/R02_I01.rc; do
 kill -0 "$(cat state/R02_I01.pid)" || { sleep 1; test -s state/R02_I01.rc; }
 sleep 5
done
test "$(cat state/R02_I01.rc)" = 0
python -c "import json; z=json.load(open('runs/R02_J2/status.json')); assert z['event'] in ('proxy_patience','target_steps') and z['step']>=1350"
python board.py R02_nextJ.json
flock -n state/gpu.lock python -u devpanel.py J
python board.py R02_startC.json
bash C1.sh
python board.py R02_endC.json
flock -n state/gpu.lock python -u devpanel.py C
echo '[DONE] comparisons'
