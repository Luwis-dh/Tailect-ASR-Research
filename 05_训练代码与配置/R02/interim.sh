#!/bin/bash
# Planned interim inference and restart test for this specific run.
set -eo pipefail
source env.sh
d=runs/R02_J2
test ! -e "$d/PAUSE"
test ! -e "$d/R02_interim_pause"
test ! -e state/R02_J2.rc
while [ ! -s "$d/checkpoints/step-00000900/checksums.json" ]; do
 test ! -e state/R02_J2.rc
 sleep 3
done
echo "[START] planned validation at 900"
( set -C; printf 'R02_interim' > "$d/PAUSE" )
while [ ! -s state/R02_J2.rc ]; do sleep 1;done
test "$(cat state/R02_J2.rc)" = 0
test "$(cat "$d/PAUSE")" = R02_interim
mv -n "$d/PAUSE" "$d/R02_interim_pause"
python -c 'import json; d=json.load(open("runs/R02_J2/latest.json")); print("[RESUMABLE]",d); assert d["step"]>=900 and d["verified_reload"]'
if flock -n state/gpu.lock python -u compare.py R02_mid --step 900 --models joint v51 base; then
 python R02_metrics.py --base runs/R02_mid/base.jsonl --v51 runs/R02_mid/v51.jsonl --new runs/R02_mid/joint900.jsonl --out runs/R02_mid/score || echo '[ERROR] scoring'
else
 echo '[ERROR] interim evaluation, still resuming training'
fi
echo '[RESUME] J2'
exec bash J2.sh --resume latest