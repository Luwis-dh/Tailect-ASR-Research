set -eu
hostname; date -Is
test "$(hostname)" = autodl-container-d9d74196c3-fc583f1c
cd /root/autodl-tmp
ls -ld tt_asr_R01
cd tt_asr_R01
ls -la; ls -l logs runs state; cat state/hashes.txt || :
df -h . / /dev/shm
nvidia-smi --query-gpu=name,memory.total,memory.used,utilization.gpu --format=csv
nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv
ps -eo pid,comm,etime,pcpu --sort=-pcpu | head -22
/root/miniconda3/bin/python -c 'import socket;s=socket.socket();s.bind(("127.0.0.1",6006));print("6006 free")' || :
wc -l ../tiantai_ready_1214/{train,validation,test,long_train,long_validation,active_manifest,manifest,excluded}.jsonl
cat ../Tailect_v5.1/generation_config.json
ls -l ../Tailect_v5.1/{config.json,model.safetensors,tokenizer.json,preprocessor_config.json}
if test -f env.sh; then source env.sh; which python; python -m pip list | grep -Ei 'transformers|torch|librosa|nagisa|^sox|soundfile|rapidfuzz|peft|accelerate' ; fi