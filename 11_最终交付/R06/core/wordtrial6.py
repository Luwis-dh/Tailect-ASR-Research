"""Create an isolated sidecar per request. Return only a local archive; do not change any defaults."""
from pathlib import Path
import sys,base64,json,fcntl,hashlib,time,torch
D=Path(__file__).resolve().parent
sys.path.insert(0,str(D/'release'))
sys.path.insert(1,str(D/'enroll'))
from runtime6 import Engine,read_audio
from register6 import register
from cold6 import install
def main(dst,word):
 assert dst.parent==(D/'io').resolve() and dst.name.startswith('learn_')
 before=time.monotonic()
 torch.set_num_threads(2)
 e=Engine()
 support=read_audio(dst/'support.wav');query=read_audio(dst/'query.wav')
 assert 1600<=len(query)<=16000*180
 out=dst/'private.pt'
 try:stats=register(e,support,word,out)
 except ValueError as exc:
  (dst/'output.json').write_text(json.dumps(dict(rejected=str(exc))))
  return
 a=e.transcribe(query)
 patch=install(e,out)
 try:b=e.transcribe(query)
 finally:patch.remove()
 data=out.read_bytes()
 z=dict(word=word,train=stats,original=a,registered=b,calls=patch.calls,elapsed=round(time.monotonic()-before,3),mib=torch.cuda.max_memory_allocated()//1048576,blob=base64.b64encode(data).decode(),sha=hashlib.sha256(data).hexdigest())
 (dst/'output.json').write_text(json.dumps(z,allow_nan=False,ensure_ascii=False))
if __name__=='__main__':
 with (D/'gpu.lock').open('a') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX)
  main(Path(sys.argv[1]).resolve(),base64.b64decode(sys.argv[2],validate=True).decode('utf-8'))
