"""Rescore the already-opened V51 alternatives using a trained memory in place, absent and displaced.
Recompute every acoustic state in isolation. Cache only per-alternative numerical decisions.
"""
from second8 import Examiner,grade
from replaydev8 import load_cache,openrule,ROOT,source,wordlist,sha_file
from comdev8 import select
from decision8 import permitted
from intake8 import assignment,in8
from listen8 import Engine,engine,torch,D
from voice8 import features
import sys,os,time,json,numpy as np
from pathlib import Path
def path(name,label):return ROOT/'training'/('verify8.'+name+'.'+label+'.npz')
def identity(name,label,modes):
 files=[Path(__file__),ROOT/'core/second8.py',D/(name+'.pt'),ROOT/'training/daily'/(label+'.v51.normal.before.jsonl')]
 return [sha_file(q) for q in files]+list(modes)
@torch.inference_mode()
def collect(name,modes):
 torch.set_num_threads(2);torch.cuda.set_per_process_memory_fraction(.42)
 e=Engine(dict(factory=False));z=Examiner(e.original,name)
 for label in ['meaning','cold','proxy']:
  dst=path(name,label);sig=identity(name,label,modes);t=time.monotonic()
  if dst.exists():
   assert np.load(dst)['sig'].tolist()==sig;continue
  e.configure(assignment(label));z.configure(e.words)
  data=load_cache('v51','before','normal',label,None)
  offsets=[0];arr=[]
  for i,(r,q) in enumerate(zip(data,in8(label),strict=True)):
   assert r['id']==q['id']
   x=engine.read_audio(q['audio'])
   for part,(a,b,hard) in zip(r['parts'],engine.bounds(x,pauses=False),strict=True):
    words=[v for v in part['offers'] if 'll' in v]
    if not words:continue
    assert len(words)==len(part['offers']) and abs(part['a']-a/16000.)<.001
    audio=x[a:b];ft=features(e.original,[audio])[0];h=e.index.encoder.frame(audio)
    d=e.index.listen(h)
    for op in modes:z.evaluate(ft,d,part,mode=op)
    arr.extend([[u['second'][op] for op in modes] for u in words])
   offsets.append(len(arr))
   if i%64==0:print('[EXAM]',name,label,i,len(arr),round(time.monotonic()-t,1),torch.cuda.max_memory_allocated()//1048576)
  y=np.asarray(arr,dtype='float32')
  assert y.shape==(len(arr),len(modes),10) and np.isfinite(y).all()
  tmp=dst.with_suffix('.part')
  with open(tmp,'wb') as f:np.savez_compressed(f,sig=sig,modes=modes,offsets=offsets,values=y)
  tmp.replace(dst);print('[DONE]',name,label,sha_file(dst),round(time.monotonic()-t,1))
def read(data,name,label):
 v=np.load(path(name,label));m=v['modes'].tolist();assert v['sig'].tolist()==identity(name,label,m)
 x=v['values'];pos=0
 for i,r in enumerate(data):
  assert v['offsets'][i]==pos
  for a in r['parts']:
   for z in a['offers']:
    if 'll' in z:
     z['second']=dict(zip(m,x[pos].tolist(),strict=True));pos+=1
 assert len(x)==v['offsets'][-1]==pos
 return m
def measure(name,label):
 r=load_cache('v51','before','normal',label,openrule('editB'));modes=read(r,name,label)
 out=dict(modes=modes,cases=[],metrics={})
 w=wordlist(label) if label!='meaning' else []
 for d in r:
  for a in d['parts']:
   for z in a['offers']:
    if 'll' not in z:continue
    if w:z['permitted']=permitted(z,a,w)
    if (z['word'],z['old']) in [('柚子','油'),('水果','暑假'),('盖子','盖'),('做饭','烧饭')]:
     v=[round(x,3) for x in [z['ll'],z['txt'],z['here'],grade(z,'manual')]+[z['second'][m][0] for m in modes]]
     out['cases'].append([z['old'],z['word'],*v])
     print('[OLD]',name,label,z['old'],z['word'],v)
 if not w:return out
 ref=source(label)[1]
 for mode in modes:
  methods=['soft','direct','absolute']
  if mode=='normal':
   methods+=['manual','here','firm','language','credit','cautious']
   if 'free' in modes:methods+=['strip']
   if 'shift' in modes:methods+=['relative']
  for style in methods:
   for d in r:
    for a in d['parts']:
     for z in a['offers']:
      if 'll' in z:z['decision']=grade(z,style,mode)
   for threshold in [-.75,-.5,-.25,0.,.25,.50,.75,1.]:
    metrics=select(r,w,ref,style,threshold)
    out['metrics'][mode+'.'+style+str(threshold)]=metrics
    if threshold==-.5:print('[COMBINE]',name,label,mode,style,[metrics.get(k,0) for k in ['good','types','gain','fp','lost','delta','worse']])
 return out
def report(name):
 res={label:measure(name,label) for label in ['meaning','cold','proxy']}
 with open(ROOT/'logs'/('second.'+name+'.json'),'x') as f:json.dump(res,f,ensure_ascii=False,allow_nan=False,indent=1)
if __name__=='__main__':
 os.umask(0o077);name=sys.argv[1]
 if sys.argv[2]!='read':collect(name,sys.argv[2:])
 report(name)

