"""Run V5.1, R07 and R08 locally on one GPU with a shared lock and unchanged audio."""
from pathlib import Path
import time,sys,json,fcntl,torch
R=Path(__file__).resolve().parent
sys.path.insert(0,str(R/'core'))
from listen8 import guarded,detach,engine
from release8 import Release as Engine,CONFIG,sha
from autoword import Engine as Old7
def run(e,x):
 obs=dict(calls=0,decodes=0)
 def watch(m,args):obs['calls']+=1
 handles=[e.w.model.thinker.audio_tower.register_forward_pre_hook(watch)]
 if isinstance(e,Engine):handles.append(e.index.encoder.w.model.thinker.audio_tower.register_forward_pre_hook(watch))
 gen=e.w.model.generate
 def generate(*a,**kw):obs['decodes']+=1;return gen(*a,**kw)
 e.w.model.generate=generate
 try:
  torch.cuda.synchronize();tic=time.perf_counter();res=e.transcribe(x);torch.cuda.synchronize()
  obs['sec']=round(time.perf_counter()-tic,6)
  return res,obs
 finally:
  for h in handles:h.remove()
  e.w.model.generate=gen
def assemble(older,prior,current):
 v,sv=older;r,sr=prior;z,sz=current;parts=[]
 for a,b,c in zip(v['segments'],r['segments'],z['segments'],strict=True):
  assert a['start']==b['start']==c['start'] and a['end']==b['end']==c['end']
  parts.append(dict(start=a['start'],end=a['end'],old_hyp=a['hyp'],r07_hyp=b['hyp'],hyp=c['hyp'],
                old_status=a['status'],r07_status=b['status'],status=c['status']))
 out=dict(version='R08',segments=parts,complete=bool(v['complete'] and r['complete'] and z['complete']),
          hits=z['hits'],r07_hits=r['hits'],text=z['text'])
 for prefix,obj in [('old',sv),('r07',sr),('new',sz)]:
  for k in ('calls','sec','decodes'):out[prefix+'_'+k]=obj[k]
 return detach(out)
class Trio:
 def __init__(self,config):
  self.a=guarded();self.b=Old7(config);self.c=Engine(config,backbone=self.a)
 def configure(self,config):
  self.b.configure(config);self.c.configure(config)
 def compare(self,x):
  result=assemble(run(self.a,x),run(self.b,x),run(self.c,x))
  result.update(release=self.c.options['revision'],policy_sha256=sha(CONFIG))
  return result
def main():
 tic=time.perf_counter();torch.set_num_threads(2)
 torch.cuda.set_per_process_memory_fraction(.54)
 x=engine.read_audio(sys.argv[1])
 if not 0<len(x)<=16000*1800:raise ValueError('录音时长超出范围')
 cfg=json.loads(Path(sys.argv[3]).read_text(encoding='utf8'))
 tracker=Trio(cfg)
 data=tracker.compare(x)
 data.update(elapsed=round(time.perf_counter()-tic,4),peak_mib=torch.cuda.max_memory_allocated()//1048576)
 Path(sys.argv[2]).write_text(json.dumps(data,ensure_ascii=False,allow_nan=False))
if __name__=='__main__':
 with (R.parent/'R06/gpu.lock').open('a') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX);main()
