"""One recording at a time. Private journals and retryable job boundaries.
No score, reference transcript, training manifest or predicted role is passed into a recognizer.
"""
import sys,os,json,time,traceback,argparse,hashlib,re,fcntl
from pathlib import Path
import numpy as np,torch
from intake8 import ROOT,GOLD_FREE,DIAG,path8,bank8,in8,assignment,sha_file
Q=ROOT.parents[1]/'Qwen3-ASR-1.7B'
H=ROOT.parent/'R06/release'
A=ROOT.parent/'R07/auto'
V=ROOT.parents[1]/'Tiantai_ASR_R03/guard51'
def dump(x):
 return json.dumps(x,ensure_ascii=False,allow_nan=False,separators=(',',':'))
def once(p,content):
 if p.exists():assert p.read_text()==content
 else:
  f=p.with_suffix(p.suffix+'.partial')
  f.write_text(content);f.replace(p)
def immutable_hash(f,data):
 return hashlib.sha256((str(f)+'|'+dump(data)).encode()).hexdigest()
def locked(f):
 with open(f,'a') as stream:
  fcntl.flock(stream,fcntl.LOCK_EX|fcntl.LOCK_NB)
  yield
from contextlib import contextmanager
with_lock=contextmanager(locked)
def chunks(path):
 if not path.exists():return []
 v=[]
 with open(path,'rb+') as f:
  while True:
   pos=f.tell();s=f.readline()
   if not s:break
   if not s.endswith(b'\n'):
    f.truncate(pos);break
   v.append(json.loads(s))
 return v
def unwind(p):
 if isinstance(p,dict):return {k:unwind(v) for k,v in p.items()}
 if isinstance(p,(list,tuple)):return [unwind(v) for v in p]
 if isinstance(p,np.generic) or torch.is_tensor(p):return p.item()
 return p
def full_events(spec,events):
 # Canonical field required by the sealed meaning scorer. The R07 label means
 # the gate participated; always retain the original reason, actual text, and used field.
 reason={'参与选字':'写入','原解码已听到':'原稿已有','近音待听':'待听'}
 v=unwind(events)
 if spec['method']=='r07':
  for h in v:
   k=reason[h['reason']]
   assert h.get('state',k)==k
   h['state']=k
 return v
def constructor(spec,cfg):
 method=spec['method']
 if method=='r06':
  sys.path.insert(0,str(H))
  import runtime6,engine
  assert Path(engine.__file__).resolve()==(H/'engine.py').resolve()
  return runtime6.Engine(),engine
 if method=='f1':
  folder=ROOT.parents[1]/'Tiantai_ASR_R03'
  sys.path.insert(0,str(folder))
  import engine,r3_stream
  assert Path(r3_stream.__file__).resolve()==(folder/'r3_stream.py').resolve()
  assert Path(engine.__file__).resolve()==(folder/'engine.py').resolve()
  return r3_stream.Engine(folder/'model'),engine
 sys.path.insert(0,str(A))
 import engine
 assert Path(engine.__file__).resolve()==(A/'engine.py').resolve()
 if method=='r07':
  from autoword import Engine
  return Engine(cfg,mode=spec.get('mode','c')),engine
 if method=='v51':
  from listen8 import guarded
  return guarded(),engine
 if method=='speech':
  from voice8 import model
  return model(spec['base']),engine
 if method=='basic':
  from listen8 import Engine
  return Engine(cfg,base=spec.get('base','v51'),mode=spec.get('mode','normal')),engine
 if method=='r08':
  from release8 import Release
  return Release(cfg,base=spec.get('base','v51'),mode=spec.get('mode','normal')),engine
 if method=='focus':
  from focusdecode8 import Selected
  return Selected(spec['weight'],cfg,mode=spec['mode'],threshold=spec['threshold']),engine
 if method=='memory':
  from talk8 import Speller
  return Speller(spec['weight'],cfg,mode=spec['mode'],gate=spec.get('gate'),threshold=spec.get('threshold')),engine
 raise ValueError('method')
def summarize(model,panel,rows,secs,built,signature):
 ts=np.array([r['perf']['time'] for r in rows]);audio=np.array([r['perf']['duration'] for r in rows])
 assert len(rows)>=5 and (ts>=0).all() and audio.sum()>0
 def quantiles(x):
  return [round(float(q),6) for q in np.quantile(x,[.5,.9,.95,.99])]
 out=dict(method=model,panel=panel,n=len(rows),seconds=round(float(audio.sum()),4),compute=round(float(ts.sum()),4),
     realtime=round(float(ts.sum()/audio.sum()),6),min_compute_built=round(built,5),ready_elapsed=round(secs,4),
     q50_90_95_99=quantiles(ts),rtf50_90_95_99=quantiles(ts/audio),
     segments=sum(r['perf']['segments'] for r in rows),warm_starts=sum(r['perf']['first'] for r in rows),
     incomplete=sum(not r['complete'] for r in rows),peak=max(r['perf']['peak'] for r in rows),
     reserved=max(r['perf']['reserved'] for r in rows),signature=signature)
 measured=np.array([not r['perf']['first'] for r in rows])
 if measured.sum()>=5:
  out.update(warmed_n=int(measured.sum()),warm_q=quantiles(ts[measured]),warm_rtf=round(float(ts[measured].sum()/audio[measured].sum()),6))
 for name,mask in [('small',audio<3),('mid',(audio>=3)&(audio<10)),('big',(audio>=10)&(audio<=25)),('long',audio>25)]:
  if mask.sum()<5:continue
  out[name]=dict(n=int(mask.sum()),q=quantiles(ts[mask]),rtf=round(float(ts[mask].sum()/audio[mask].sum()),6))
 return out
def one(panel,key,spec,folder,digest,limit=0):
 assert panel in GOLD_FREE+DIAG and re.fullmatch(r'[a-zA-Z0-9_-]+',key)
 assert limit==0 or (panel in ('cold','proxy','meaning') and limit>=5)
 folder.mkdir(mode=0o700,exist_ok=True,parents=True)
 bank=bank8(panel,spec.get('role'))
 ref=dict(run=digest,model=key,panel=panel,spec=spec,query=sha_file(path8(panel)),bank=sha_file(bank),limit=limit)
 code=immutable_hash(panel,ref)
 journal=folder/(key+'.journal')
 final=folder/(key+'.jsonl');meta=folder/(key+'.summary.json')
 with with_lock(folder/(key+'.lock')):
  once(folder/(key+'.identity'),dump(ref))
  data=in8(panel)
  if limit:data=data[:limit]
  if final.exists() and meta.exists():
   assert len(chunks(final))==len(data) and sha_file(final)==json.load(open(meta))['outputs']
   print('[RETAIN]',key,panel,len(data));return
  if final.exists():assert not journal.exists()
  rows=chunks(final if final.exists() else journal)
  assert [u['id'] for u in rows]==[u['id'] for u in data[:len(rows)]]
  startup=time.perf_counter()
  if len(rows)<len(data):
   cfg=assignment(panel,spec.get('role'))
   if spec.get('auxiliary'):
    from earside8 import extra
    # Match the identical support records to their additional projection, never queries.
    cfg=extra(cfg,bank.stem)
   torch.cuda.reset_peak_memory_stats()
   model,engine=constructor(spec,cfg)
   torch.cuda.synchronize();built=time.perf_counter()-startup;tic=time.perf_counter()
   print('[RUN8]',key,panel,len(rows),len(data),round(built,3),torch.cuda.max_memory_allocated()//1048576)
   z0=len(rows)
   with open(journal,'a') as stream:
    for j in range(z0,len(data)):
     q=data[j]
     current=time.perf_counter()
     x=engine.read_audio(q['audio'])
     assert x.ndim==1 and len(x)>0 and np.isfinite(x).all()
     ready=time.perf_counter()
     result=model.transcribe(x)
     torch.cuda.synchronize()
     dt=time.perf_counter()-ready
     item=dict(id=q['id'],text=result['text'],complete=bool(result['complete']))
     if 'hits' in result:item['hits']=full_events(spec,result['hits'])
     item.update(perf=dict(time=round(dt,6),duration=len(x)/16000.,load=round(ready-current,6),
          peak=int(torch.cuda.max_memory_allocated()//1048576),reserved=int(torch.cuda.max_memory_reserved()//1048576),
          built=round(built,5),first=j==z0,segments=len(result['segments'])))
     # Keep boundaries and uncertainty for local review. Calls may never leave the instance.
     if panel not in ('phone','natural','scarce'):
      item['segments']=[{k:r[k] for k in ('start','end','status','hyp')} for r in result['segments']]
     print(dump(item),file=stream,flush=True);rows.append(item)
     if (j+1)%50==0:
      os.fsync(stream.fileno());print('[STEP8]',key,panel,j+1,len(data),round(time.perf_counter()-tic,1))
    os.fsync(stream.fileno())
   del model
  assert [r['id'] for r in rows]==[r['id'] for r in data]
  if journal.exists():journal.replace(final)
  assert chunks(final)==rows
  span=sum(v['perf']['time']+v['perf']['load'] for v in rows)
  out=summarize(key,panel,rows,span,min(r['perf']['built'] for r in rows),code)
  out['outputs']=sha_file(final);once(meta,dump(out))
  print('[END8]',key,panel,len(rows),out['realtime'],out['peak'],out['outputs'])
def entry(c):
 torch.set_num_threads(2);torch.cuda.set_per_process_memory_fraction(.51)
 os.umask(0o077)
 if c.dev:
  assert c.panel in ('cold','proxy','meaning')
  assert re.fullmatch(r'[a-zA-Z0-9_-]+',c.dev)
  folder=ROOT/'training/procedure'/c.dev/c.panel
  spec=json.loads(c.spec);sha='DEV-'+c.dev
 else:
  assert not c.spec and c.limit==0
  from freeze8 import verify
  plan=verify(c.sha)
  assert c.key in plan['panels'][c.panel]
  spec=plan['models'][c.key];sha=c.sha
  folder=ROOT/'formal'/plan['label']/c.panel
 one(c.panel,c.key,spec,folder,sha,c.limit)
if __name__=='__main__':
 p=argparse.ArgumentParser()
 p.add_argument('panel');p.add_argument('key');p.add_argument('--sha');p.add_argument('--dev');p.add_argument('--spec')
 p.add_argument('--limit',type=int,default=0)
 try:entry(p.parse_args())
 except Exception as err:
  print('[ERROR]',type(err).__name__,[(Path(f.filename).name,f.lineno) for f in traceback.extract_tb(err.__traceback__)])
  sys.exit(1)

