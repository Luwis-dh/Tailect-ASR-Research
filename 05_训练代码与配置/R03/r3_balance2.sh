#!/usr/bin/env bash
set -euo pipefail
cd /root/autodl-tmp/tt_asr_R01
[[ "$(hostname)" == autodl-container-d9d74196c3-fc583f1c ]]
source env.sh
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 TOKENIZERS_PARALLELISM=false
umask 077
case "${1:-}" in
  --selftest|--pretest)
    [[ "$#" == 1 ]]
    export CUDA_VISIBLE_DEVICES=""
    exec python -Bu r3_balance2.py "$1"
    ;;
esac
exec python -Bu r3_balance2.py --out runs/R03_E5 --train-ids runs/R02_audit/train.ids --val-ids runs/R02_audit/validation.ids --allow-110 --language Tiantai --rank 16 --layers 28 --batch 16 --accum 2 --lr 0.000034 --warmup 140 --steps 4000 --eval-every 800 --save-every 800 --val-batch 12 --patience 6 --seed 37401 "$@"
