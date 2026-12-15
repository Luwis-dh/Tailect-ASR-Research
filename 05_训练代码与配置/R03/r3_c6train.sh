#!/usr/bin/env bash
set -euo pipefail
cd /root/autodl-tmp/tt_asr_R01
[[ "$(hostname)" == autodl-container-d9d74196c3-fc583f1c ]]
source env.sh
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 TOKENIZERS_PARALLELISM=false
umask 077
if [[ "${1:-}" == --selftest ]]; then
    export CUDA_VISIBLE_DEVICES=""
fi
exec python -Bu r3_c6train.py "$@"
