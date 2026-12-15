"""CV01. Synchronous probability fusion across three uncut audio views.
No training, no truncation, no labels in inference, no second prefix. Development pilot."""
from pathlib import Path as P
import os,time,sys,collections,hashlib,json,gc
import torch,numpy as np
import r3_cand4 as c
import r3_status
ac=c.ac;sp=c.sp;m=sp.m
r3_status.enable(m)
TAGS={'R03_E3':'1280','R03_F0':'1280'}
ROOT=P('runs/R03_CV01')
VIEW=((0,0),(110,230),(230,110))
def stack(xs):
 ys=[]
 for x in xs:
  for l,r in VIEW:
   a=np.pad(x,(16*l,16*r)) if l+r else x
   assert np.array_equal(a[16*l:16*l+len(x)],x)
   ys.append(a)
 return ys
def pool(v):
 assert v.ndim==3 and v.shape[0]%3==0 and v.shape[1]==1
 s=v[:,0,:].float().view(-1,3,v.shape[-1]).log_softmax(-1)
 p=torch.logsumexp(s,1)-1.0986122886681098
 return p.repeat_interleave(3,0)[:,None].to(v.dtype)
def fused(model,xs,mode):
 # All variants see the same count and order of padded utterances in both conditions.
 handle=None
 if mode:
  handle=model.w.model.thinker.lm_head.register_forward_hook(lambda m,a,out:pool(out))
 try:
  t=time.monotonic()
  out=model.batch(xs,diagnostic=True)
  dt=time.monotonic()-t
 finally:
  if handle:handle.remove()
 assert len(out)==len(xs)
 return out,dt
def plain(z):return m.norm(z['hyp'])
def good(z):return z['status']=='ok' and plain(z)
def select(x,y):
 assert len(x)==len(y)==3
 u=list(map(plain,x));v=list(map(plain,y))
 med=min(range(3),key=lambda i:(not good(x[i]),sum(ac.Lev.distance(u[i],t) for t in u),i))
 disagree=not all(z['token_ids']==y[0]['token_ids']for z in y)
 if disagree:assert not all(good(z) for z in y)
 rejected=disagree or not all(good(z) for z in y)
 # No retry: a failed consensus is counted against it, even when a side looks plausible.
 first=y[0] if not rejected else dict(y[0],status='error')
 return dict(original=x[0],pre110=x[1],pre230=x[2],median=x[med],mix=first),rejected
def record(t,r,d):
 base=d['original'];ref=r['ref'];n=m.norm(ref)
 for name,z in d.items():
  y=plain(z);b=plain(base)
  h=m.score(dict(ref=ref,hyp=z['hyp'],status=z['status']))
  s=t.setdefault(name,collections.Counter())
  for k in ('errors','insert','delete','sub','neg_miss','neg_extra','number_miss','number_extra','correction_miss','approx_miss','uncertain','failed','blank','drop6'):
   s[k]+=int(h[k])
  a=ac.Lev.distance(n,y);f=ac.Lev.distance(n,b)
  s.update(n=1,chars=len(n),exact=int(y==n),changed=int(b!=y),fixed=int(n==y!=b),broke=int(n==b!=y),
    gained=int(n and n in y and n not in b or False),lost=int(n and n in b and n not in y or False),
    better=int(a<f),worse=int(a>f), novel=int(y not in {plain(d[k])for k in ('original','pre110','pre230')}))
def batchrun(tag,rows,waves,n):
 model=c.factory(tag,TAGS[tag])
 xs=stack([waves[rows[0]['id']]])
 for mode in (False,True):fused(model,xs,mode)
 torch.cuda.reset_peak_memory_stats()
 metrics=collections.defaultdict(dict);cost=[];count=0;dis=collections.Counter();changes=0
 for start in range(0,len(rows),n):
  batch=rows[start:start+n]
  xs=stack([waves[r['id']] for r in batch])
  cc={mode:fused(model,xs,mode) for mode in ([False,True] if (start//n)%2==0 else [True,False])}
  cost.append([len(batch),cc[False][1],cc[True][1]])
  for j,r in enumerate(batch):
   orig,mix=[cc[mode][0][3*j:3*j+3]for mode in (False,True)]
   d,rejected=select(orig,mix)
   count+=int(rejected)
   gs=['all','source/'+r['group'],'seen/'+str(r['in_source_train'])]
   if r['group']=='yubao_sentence' and 0<len(m.norm(r['ref']))<=4:gs.append('lex')
   if len(set(map(plain,orig)))>1:gs.append('unstable')
   for k in gs:record(metrics[k],r,d)
   # A changed shape alone does not establish a polarity or numerical error.
   for k in ('mix','median'):
    old=m.score(dict(ref=r['ref'],hyp=orig[0]['hyp'],status=orig[0]['status']))
    new=m.score(dict(ref=r['ref'],hyp=d[k]['hyp'],status=d[k]['status']))
    for col in ('neg_miss','neg_extra','number_miss','number_extra','drop6','approx_miss','correction_miss'):
     dis[k+'_worse_'+col]+=int(new[col]>old[col]);dis[k+'_better_'+col]+=int(new[col]<old[col])
  done=min(len(rows),start+len(batch));ts=time.time()
  ac.write(ROOT/'progress.json',dict(ts=ts,tag=tag,done=done,total=len(rows)))
  print('[CV]',tag,done,len(rows),flush=True)
 a=metrics['all'];assert metrics['lex']['original']['n']==42 and a['mix']['n']==447
 def passed(z):
  return (z['errors']<=min(a['original']['errors'],a['median']['errors'])-15
    and all(z[k]<=a['original'][k]for k in ['delete','drop6','insert','failed','blank','neg_miss','neg_extra','number_miss','number_extra']))
 return dict(tag=tag,summary=metrics,changed_events=dis,triplet_failures=count,pass_gate=passed(a['mix']),cost=cost,
    peak_mib=int(torch.cuda.max_memory_allocated()/2**20))
def run():
 os.umask(0o077)
 assert ac.digest(sp.PART/'dev1.ids')=='16673f12e304d78c346184f20a5804e7d5cc4f4417a6575f392df15cdcab67d8'
 rows=sorted([r for r in sp.subset('dev1')if 0<r['sec']<=9],key=lambda r:(r['sec'],r['id']))
 assert len(rows)==447
 waves={r['id']:ac.read_audio(r['a'])for r in rows}
 assert all(0<len(x)<=144000 for x in waves.values())
 ROOT.mkdir(exist_ok=True)
 cfg=dict(models={k:c.describe(k,v)for k,v in TAGS.items()},version=ac.digest(__file__),offsets=list(map(list,VIEW)),n=12,ids=sp.seal([r['id'] for r in rows]))
 sp.bind(ROOT/'design.json',cfg);res={}
 for tag in TAGS:
  f=ROOT/(tag+'.json')
  if not f.exists():
   x=batchrun(tag,rows,waves,cfg['n']);ac.write(f,x);del x
   gc.collect();torch.cuda.empty_cache()
  res[tag]=ac.read(f)
 ac.write(ROOT/'summary.json',dict(design=ac.digest(ROOT/'design.json'),models=res,pass_gate=all(v['pass_gate']for v in res.values())))
def test():
 x=torch.randn(3,3,1,60)
 z=pool(x.flatten(0,1)).view_as(x)
 assert torch.allclose(z[:,0].exp(),x.softmax(-1).mean(1),rtol=1e-5) and torch.equal(z[:,1],z[:,2])
 assert torch.allclose(z,pool(x.flip(1).flatten(0,1)).view_as(x),atol=2e-6)
 x=np.arange(300,dtype=np.float32);assert len(stack([x,x]))==6
 u=[dict(hyp=t,status='ok',token_ids=[i])for i,t in enumerate(['三点','四点','四点'])]
 d,bad=select(u,[u[0]]*3);assert plain(d['median'])==plain(u[1]) and not bad
 t={};record(t,{'ref':'三点'},d);assert t['median']['broke']==1
 print('[CV PASS]')
if __name__=='__main__':
 assert __debug__
 if sys.argv[1:]==['--self-test']:test()
 else:assert not sys.argv[1:];run()
