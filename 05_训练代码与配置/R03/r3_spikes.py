"""Replay selected synthetic repetitions in isolation. Time the entire warm request.
Never use a synthetic boundary to rescue a recognition. Rescue uses only waveform energy."""
import json,os,argparse,time,gc,hashlib,collections,tempfile,sys,math
import numpy as np
import soundfile as sf
import torch
from pathlib import Path as P
import r3_number as n
import r3_cand2 as c
ac=c.ac
prev=P('runs/R03_N1')
def safe_gap(x):
 # Longest low energy region in the interior. Refuse speech cutting.
 sr=16000;f=160
 e=np.sqrt((x[:len(x)//f*f].reshape(-1,f).astype('float64')**2).mean(1))
 cut=min(.005,max(.0001,np.quantile(e,.95)*.018))
 z=np.r_[0,(e<cut).astype('int8'),0]
 runs=[(j-i,i,j)for i,j in zip(np.where(np.diff(z)>0)[0],np.where(np.diff(z)<0)[0]) if j-i>=22 and i>=80 and len(e)-j>=80]
 if not runs:return None
 size,i,j=max(runs,key=lambda a:(a[0],-abs(a[1]+a[2]-len(e))))
 return int((i+j)*f//2)
def score(job,row,db):
 hyp=row['hyp']
 target=[y for ch in job['seq'] if ch.isupper() for y in n.tokens(db[job[ch]]['ref'])]
 z=n.classify(target,n.tokens(hyp))
 h=n.met.norm(hyp)
 dup=0
 for l in range(1,min(31,len(h)//3+1)):
  for j in range(len(h)-3*l+1):
   head=h[j:j+l];k=j+l
   while h[k:k+l]==head:k+=l
   if k-j>=3*l:dup=max(dup,k-j)
 return {**{k:z[k]for k in ['required','reported','exact','all_units_and_values_exact','missing_raw','extra_raw']},
   'chars':len(h),'tokens':row['tokens'],'status':row['status'],'marked':bool(n.met.MARK.search(hyp)),
   'repeat3_chars':dup,'digest':n.digest(hyp)}
def run(a):
 os.umask(0o077)
 root=P('runs/R03_N2'+a.suffix)
 assert a.suffix=='' or a.suffix.isalnum()
 root.mkdir(mode=0o700,exist_ok=True)
 assert ac.digest(prev/'summary.json')=='152fb36659b83b2bef769d848e1dd67bd6b5a39dee343c8916d23055a3bcc9bf'
 rows=c.sp.subset('dev1')
 pairs,public=n.design(rows,20)
 plan,make,db=n.prepare(rows,pairs,ac)
 assert n.digest(plan)==ac.read(prev/'binding.json')['plan'] and n.digest(plan)==n.digest(ac.read(prev/'design_private.json'))
 review=ac.read(prev/'summary.json')
 flagged=set()
 for k,digest in review['prediction_hashes'].items():
  f=prev/(k+'_private.json');assert ac.digest(f)==digest
  flagged.update(j for j,v in ac.read(f).items() if v['status']!='ok')
 assert flagged=={'n014_aba','n015_aba'}
 keys=[t+'_'+s for s in ('a','b','ab','ba','aba','aza','bab','bzb') for t in ('n014','n015')]
 keys+=list(sorted(flagged))*2
 tags=a.models or ['v51','vguard','base','r02','E0@1280','E1@1280','F0@1280']
 slots={}
 for spec in tags:
  if spec in ('v51','vguard','base','r02'):slots[spec]=(spec,'best')
  else:
   tag,step=spec.split('@')
   assert tag.isalnum() and step.isnumeric()
   slots[spec]=('R03_'+tag,step)
 binding=dict(code=ac.digest(__file__),driver=ac.digest(n.__file__),input=n.digest(plan),parent=ac.digest(prev/'summary.json'),keys=keys,
              slots={k:c.sp.seal(c.describe(*v)) for k,v in slots.items()})
 n.bind(root/'binding.json',binding)
 print('[PANEL]',len(keys),list(slots),flush=True)
 if a.plan:return
 start=time.monotonic()
 mode=lambda m:'guard' if isinstance(m,ac.Engine) else 'auto'
 with tempfile.TemporaryDirectory(dir=root) as tmp:
  tmp=P(tmp)
  def put(k,x):
   p=tmp/(k+'.wav')
   if not p.exists():sf.write(p,x,n.SR,subtype='FLOAT')
   return dict(a=str(p))
  inputs={k:put(k,make(k))for k in set(keys)}
  warm=put('warm',make(next(z for z in sorted(plan['jobs']) if z.endswith('_a') and z not in inputs)))
  def decode(m,q):
   torch.cuda.synchronize();s=time.monotonic();r=ac.runbatch(m,[q])[0];torch.cuda.synchronize()
   return r,time.monotonic()-s
  result={}
  # Each completed system is a durable atomic unit. Preserve interrupted attempts separately.
  for i,(key,spec) in enumerate(slots.items()):
   dest=root/('rep_'+key.replace('@','_')+'.json')
   if dest.exists():
    result[key]=ac.read(dest);continue
   print('[INIT]',key,flush=True)
   model=c.factory(*spec);r,t=decode(model,warm)
   results=dict(mode=mode(model),warm_s=t,attempts=[],guard_batch=None)
   if key=='vguard':
    cache=root/'control_private.json'
    preds=n.predict(model,ac,plan,make,cache,root,key,16)
    results['guard_batch']=n.aggregate([n.assess(p,db,preds) for p in pairs])
   torch.cuda.reset_peak_memory_stats()
   for j,k in enumerate(keys):
    x=make(k);job=plan['jobs'][k]
    r,s=decode(model,inputs[k])
    v=dict(key=k,index=j,seconds=len(x)/16000,elapsed=s,first=score(job,r,db),rescue=None)
    if r['status']!='ok':
     pivot=safe_gap(x)
     if pivot is not None:
      qs=[put(k+'_head',x[:pivot]),put(k+'_tail',x[pivot:])]
      assert np.array_equal(np.concatenate([ac.read_audio(q['a'])for q in qs]),x)
      pieces=[decode(model,q) for q in qs]
      merge=dict(hyp=' '.join(t['hyp'] for t,u in pieces),tokens=sum(t['tokens']for t,u in pieces),
        status=next((t['status']for t,u in pieces if t['status']!='ok'),'ok'))
      v['rescue']=dict(pivot=pivot/16000,extra_seconds=sum(u for t,u in pieces),**score(job,merge,db))
    results['attempts'].append(v)
    with (root/'attempts.jsonl').open('a') as log:print(json.dumps(dict(tag=key,ts=time.time(),**v)),file=log)
    n.save(root/'progress.json',dict(step=i*len(keys)+j+1,total=len(slots)*len(keys),ts=time.time(),model=key))
   results['peak_mib']=torch.cuda.max_memory_allocated()/2**20
   n.save(dest,results);result[key]=results
   print('[END]',key,round(max(v['elapsed']for v in results['attempts']),3),collections.Counter(v['first']['status']for v in results['attempts']),flush=True)
   del model;gc.collect();torch.cuda.empty_cache()
 n.save(root/'summary.json',dict(binding=binding,models=result,last_session_s=time.monotonic()-start))
if __name__=='__main__':
 assert __debug__
 p=argparse.ArgumentParser()
 p.add_argument('--plan',action='store_true')
 p.add_argument('--suffix',default='')
 p.add_argument('--models',nargs='+')
 run(p.parse_args())
