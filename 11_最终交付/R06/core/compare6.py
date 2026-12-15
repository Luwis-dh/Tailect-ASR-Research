"""Private file-to-file comparison. Load each model once. Serialized by R06/gpu.lock."""
import sys,time,json,fcntl,torch
from pathlib import Path
D=Path(__file__).resolve().parent
G=D.parents[1]/'Tiantai_ASR_R03/guard51'
sys.path.insert(0,str(D/'release'))
sys.path.insert(1,str(G))
from runtime6 import Engine,read_audio
import r3_stream
def count(e):
 calls=[]
 handle=e.w.model.thinker.audio_tower.register_forward_pre_hook(lambda m,a:calls.append(1))
 return calls,handle
def compare(old,new,x):
 def run(e):
  calls,h=count(e)
  try:
   torch.cuda.synchronize();start=time.perf_counter()
   z=e.transcribe(x)
   torch.cuda.synchronize()
   return z,time.perf_counter()-start,len(calls)
  finally:h.remove()
 a,ts,ca=run(old);b,tn,cb=run(new)
 assert len(a['segments'])==len(b['segments']) and cb<=len(b['segments'])
 output=[]
 for s,t in zip(a['segments'],b['segments']):
  assert (s['start'],s['end'])==(t['start'],t['end'])
  output.append(dict(start=s['start'],end=s['end'],old_hyp=s['hyp'],hyp=t['hyp'],old_status=s['status'],status=t['status']))
 return dict(version=new.version,segments=output,text=b['text'],complete=a['complete'] and b['complete'],old_sec=ts,new_sec=tn,old_calls=ca,new_calls=cb)
def main():
 start=time.time()
 x=read_audio(sys.argv[1])
 if not 0<len(x)<=16000*1800:raise ValueError('录音长度不在范围内')
 torch.set_num_threads(2)
 old=r3_stream.Engine(G/'model')
 new=Engine()
 result=compare(old,new,x)
 result.update(elapsed=time.time()-start,peak_mib=torch.cuda.max_memory_allocated()//2**20)
 Path(sys.argv[2]).write_text(json.dumps(result,ensure_ascii=False,allow_nan=False))
if __name__=='__main__':
 with (D/'gpu.lock').open('a') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX);main()
