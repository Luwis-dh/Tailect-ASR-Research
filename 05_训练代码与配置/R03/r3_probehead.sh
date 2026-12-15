#!/usr/bin/env bash
set -euo pipefail
cd /root/autodl-tmp/tt_asr_R01
[[ "$(hostname)" == autodl-container-d9d74196c3-fc583f1c ]]
source env.sh
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
case "${1:-}" in
  precheck) exec python -Bu r3_probehead.py --precheck ;;
  selfcheck) exec python -Bu r3_probehead.py --selfcheck ;;
  EP0|EP1|EP2) arm="$1"; shift ;;
  *) printf '%s\n' 'Expected precheck, selfcheck, EP0, EP1 or EP2' >&2; exit 2 ;;
esac
exec python -Bu r3_probehead.py --ep "$arm" --out "runs/R03_$arm" \
  --train-ids runs/R02_audit/train.ids --val-ids runs/R02_audit/validation.ids \
  --allow-110 --language Tiantai --rank 16 --layers 28 --batch 8 --accum 4 \
  --lr 0.000032 --warmup 20 --steps 320 --eval-every 160 --save-every 80 \
  --val-batch 12 --patience 4 --seed 43617 "$@"
