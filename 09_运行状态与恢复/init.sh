set -eu
test "$(hostname)" = autodl-container-d9d74196c3-fc583f1c
cd /root/autodl-tmp
umask 077
mkdir tt_asr_R01
cd tt_asr_R01
mkdir logs runs state
head -40 ../Qwen3-ASR/pyproject.toml
nohup sha256sum ../Tailect_v5.1/{model.safetensors,config.json,tokenizer.json,preprocessor_config.json} ../tiantai_ready_1214/{train,validation,active_manifest}.jsonl > state/hashes.txt 2>logs/hash.err </dev/null & echo $!

