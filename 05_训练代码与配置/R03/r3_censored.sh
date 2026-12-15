#!/bin/bash
set -euo pipefail
cd /root/autodl-tmp/tt_asr_R01
[[ $(hostname) = autodl-container-d9d74196c3-fc583f1c ]]
source env.sh
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
exec python -Bu r3_censored.py --out runs/R03_E2 --train-ids runs/R02_audit/train.ids --val-ids runs/R02_audit/validation.ids --allow-110 --language Tiantai --rank 16 --layers 28 --batch 16 --accum 2 --lr 0.000065 --warmup 56 --steps 1280 --eval-every 320 --save-every 320 --val-batch 12 --patience 4 --seed 3505 "$@"
