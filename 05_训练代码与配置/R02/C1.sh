#!/bin/bash
set -eo pipefail
cd /root/autodl-tmp/tt_asr_R01
source env.sh
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
exec flock -n state/gpu.lock python -u curriculum.py --out runs/R02_C1 --train-ids runs/R02_audit/train.ids --val-ids runs/R02_audit/validation.ids --allow-110 --language Tiantai --rank 16 --layers 28 --batch 16 --accum 2 --lr 0.000052 --warmup 24 --steps 480 --eval-every 160 --save-every 160 --val-batch 12 --patience 3 --seed 1215 "$@"
