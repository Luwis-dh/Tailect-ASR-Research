set -e
cd /root/autodl-tmp/tiantai_ready_1214
ls -d /root/*conda* /root/*conda*/bin/python* /usr/local/bin/python* || :
command -v python3 || :
ss -ltnp | grep -E '6006|tensorboard|600[0-9]' || :
ps -p 1209 -o args | sed 's/--logdir.*/[logdir omitted]/'
cat /proc/net/tcp* | grep -i ':1776' || :
ls ../Qwen3-ASR
export PATH=/root/miniconda3/bin:$PATH
python - <<'PY'
import socket,importlib.metadata as m,sys,json,wave
s=socket.socket()
print('6006 loopback connection',s.connect_ex(('127.0.0.1',6006)))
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
