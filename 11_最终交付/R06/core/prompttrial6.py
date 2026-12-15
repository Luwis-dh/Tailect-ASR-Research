"""Ephemeral cue and V51. Each run uses one audio pass for each test segment."""
from onecue6 import *
from runtime6 import read_audio
import base64,fcntl,time
def trial(dst,term):
 assert dst.parent==(D/'io').resolve() and dst.name.startswith('learn_')
 torch.set_num_threads(2);tic=time.monotonic()
 x=read_audio(dst/'support.wav');test=read_audio(dst/'query.wav')
 assert 1600<=len(test)<=16000*180
 e=old()
 v=e.transcribe(test)
 try:d,span=prompt(e,x,term)
 except ValueError as exc:
  (dst/'output.json').write_text(json.dumps(dict(rejected=str(exc))))
  return
 z=e.transcribe(test)
 meta=dict(crop_samples=[int(q) for q in span],training_steps=0,peak=d.peak)
 d.remove()
 result=dict(word=term,train=meta,original=v,registered=z,calls=d.calls,elapsed=round(time.monotonic()-tic,3),mib=torch.cuda.max_memory_allocated()//1048576,context=True)
 (dst/'output.json').write_text(json.dumps(result,ensure_ascii=False,allow_nan=False))
if __name__=='__main__':
 with (D/'gpu.lock').open('a') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX)
  trial(Path(sys.argv[1]).resolve(),base64.b64decode(sys.argv[2],validate=True).decode('utf8'))
