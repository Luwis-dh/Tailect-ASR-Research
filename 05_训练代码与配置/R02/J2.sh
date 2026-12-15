#!/bin/bash
set -eo pipefail
cd /root/autodl-tmp/tt_asr_R01
source env.sh
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
if [ "$#" -eq 0 ]; then python -u select_ids.py; fi
exec flock -n state/gpu.lock python -u adapt.py --out runs/R02_J2 --train-ids runs/R02_audit/train.ids --val-ids runs/R02_audit/validation.ids --allow-110 --language Tiantai --rank 16 --layers 28 --batch 32 --accum 1 --lr 0.00016 --warmup 110 --steps 3600 --eval-every 450 --save-every 450 --val-batch 12 --patience 3 "$@"
