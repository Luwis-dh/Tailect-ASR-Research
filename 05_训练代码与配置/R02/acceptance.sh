#!/bin/bash
# Run only after development signoff. Freeze before any holdout audit or generation.
set -eo pipefail
source env.sh
exec 8>state/gpu.lock
flock -n 8
if [ ! -s state/frozen.json ];then python -u freeze.py; fi
python -c 'from contract import check;print("[IDENTITY]",check()["time"])'
j=$(python -c 'import json;print(json.load(open("state/frozen.json"))["step"])')
c=$(python -c 'import json;print(json.load(open("state/frozen.json"))["extra"])')
if [ ! -s runs/R02_audit/final.json ];then python -u audit_sealed.py --final;fi
for name in R02_latency R02_all;do
 if [ "$name" = R02_latency ];then
  mode=single
  scope=latency
  models=(v51 base release vguard)
 else
  mode=batch
  scope=all
  models=(v51 base release vguard)
 fi
 python board.py "$name.json"
 python -u accept.py "$name" --split test --scope "$scope" --mode "$mode" --step "$j" --extra "$c" --models "${models[@]}"
 p=runs/$name
 if [ ! -f "$p/score/summary.json" ];then
  python R02_metrics.py --base "$p/base.jsonl" --v51 "$p/v51.jsonl" --new "$p/release.jsonl" --out "$p/score"
 fi
 if [ ! -f "$p/guard/summary.json" ];then
  python R02_metrics.py --base "$p/base.jsonl" --v51 "$p/v51.jsonl" --new "$p/vguard.jsonl" --out "$p/guard"
 fi
 python evidence.py "$p"
done
echo '[DONE] acceptance'