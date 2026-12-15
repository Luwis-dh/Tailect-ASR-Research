set -eu
source env.sh
test "$(hostname)" = autodl-container-d9d74196c3-fc583f1c
sha256sum --check R04/frozen.sha256
python -u R04/bench.py natural
python R04/export.py
if ! test -f R04/natural/result/summary.json; then
 python R04/natural/score.py --out R04/natural/result V51=R04/V51.jsonl F1=R04/F1.jsonl R04=R04/R04.jsonl Vote=R04/Vote.jsonl CTC=R04/CTC.jsonl
fi
python -u R04/bench.py hold
python -u R04/bench.py inventory
echo '[DONE] final'
