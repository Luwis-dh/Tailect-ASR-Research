"""Loopback service backend. Serializes GPU use with the R06 workers."""
from pathlib import Path
import torch,json,fcntl,sys,time
R=Path(__file__).resolve().parent;G=R.parents[1]/'Tiantai_ASR_R03/guard51'
sys.path.insert(0,str(R/'auto'));sys.path.insert(1,str(G))
from autoword import Engine,read_audio
import r3_stream
def run(e,x):
 calls=[];decodes=[]
 h=e.w.model.thinker.audio_tower.register_forward_pre_hook(lambda m,a:calls.append(1))
 fn=e.w.model.generate
 def watch(*a,**kw):
  decodes.append(1);return fn(*a,**kw)
 e.w.model.generate=watch
 try:
  torch.cuda.synchronize();start=time.perf_counter();v=e.transcribe(x);torch.cuda.synchronize()
  return v,time.perf_counter()-start,len(calls),len(decodes)
 finally:h.remove();e.w.model.generate=fn
def compare(old,new,x):
 a,ts,ca,da=run(old,x);b,tn,cb,db=run(new,x)
 assert cb==db<=len(b['segments'])
 output=[]
 for s,t in zip(a['segments'],b['segments'],strict=True):
  assert (s['start'],s['end'])==(t['start'],t['end'])
  output.append(dict(start=t['start'],end=t['end'],old_hyp=s['hyp'],hyp=t['hyp'],old_status=s['status'],status=t['status']))
 return dict(version=new.version,segments=output,text=b['text'],complete=a['complete'] and b['complete'],old_sec=ts,new_sec=tn,old_calls=ca,new_calls=cb,old_decodes=da,new_decodes=db,hits=b['hits'])
def main():
 start=time.time();x=read_audio(sys.argv[1])
 if not 0<len(x)<=16000*1800:raise ValueError('录音长度不在范围内')
 torch.set_num_threads(2)
 old=r3_stream.Engine(G/'model');new=Engine(json.loads(Path(sys.argv[3]).read_text()))
 result=compare(old,new,x)
 result.update(elapsed=time.time()-start,peak_mib=torch.cuda.max_memory_allocated()//2**20)
 Path(sys.argv[2]).write_text(json.dumps(result,ensure_ascii=False,allow_nan=False))
if __name__=='__main__':
 with (R.parent/'R06/gpu.lock').open('a') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX);main()
