set -eu
hostname; date -Is; id -un
cd /root/autodl-tmp; pwd; ls -ld tt_asr_R01 || :
ls -lah Tailect_v5.1 | head -40
df -h / /root/autodl-tmp /tmp /dev/shm /root/autodl-fs || :
nvidia-smi --query-gpu=name,memory.total,memory.used,utilization.gpu,driver_version --format=csv
nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv
ps -eo pid,comm,etime,pcpu --sort=-pcpu | head -15
command -v tmux || :; which python || :; ls /root/miniconda3/envs || :
cd tiantai_ready_1214
cat summary.json; wc -l {train,validation,test,long_train,long_validation,active_manifest,manifest,excluded}.jsonl
python - <<'PY'
import socket,importlib.metadata as m,sys,json,wave
s=socket.socket()
s.bind(('127.0.0.1',6006)); print('6006 free')
print(sys.version)
for name in 'torch torchvision torchaudio qwen-asr transformers accelerate peft soundfile librosa safetensors jiwer rapidfuzz'.split():
 try: print(name,m.version(name))
 except: print('missing',name)
print(list(json.loads(next(open('active_manifest.jsonl')))))
for _ in range(1):
 f=open('train.jsonl')
 for i in range(4):
  r=json.loads(next(f))
  with wave.open(r['audio']) as a: print(r['text'].partition('<asr_text>')[0],a.getframerate(),a.getnchannels(),a.getnframes(),len(a.readframes(300)))
PY
