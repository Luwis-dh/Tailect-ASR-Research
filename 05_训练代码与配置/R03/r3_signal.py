"""Train-only matched versus mismatched audio likelihood experiment, not a transcript generator."""
import os,json,time,random,math,hashlib
from pathlib import Path as P
from collections import defaultdict,Counter
import numpy as np,torch
import adapt as a
from probe import load
from torch.nn import functional as F
A=P('runs/R02_audit'); W=P('runs/R03_signal'); W.mkdir(exist_ok=True)
MODEL=P('../Tiantai_ASR_R02/model'); md=a.read_obj(MODEL.parent/'MODEL.json')
def config():
 data=a.DATA/'train.jsonl'
 assert a.sha(data)=='f7f17b8dbd9d6bde56fce9294465f64a1a40738e2ba361c5a174c7566771b66b'
 assert md['adapter']=='381d237960c159adf89d14a66a012520c09c6bd03122b70bceb0cf6efac062ec'
 for k,h in md['model'].items():assert a.sha(MODEL/k)==h
 ids=a.read_ids(A/'train.ids');assert len(ids)==125609
 rows={}; meta=a.read_obj(A/'train_private.json')
 for i,x in enumerate(map(json.loads,data.open()),1):
  if i in ids:
   assert x['text'].startswith(a.TAG) and i==meta[i-1][0]
   rows[i]=(i,a.source(x['audio']),x['audio'],x['text'][len(a.TAG):])
 groups=defaultdict(list)
 for i in sorted(ids):groups[int(meta[i-1][2]*1.5)].append(i)
 rng=random.Random(3501); blocks=[]
 for _,pool in sorted(groups.items()):
  rng.shuffle(pool);size=48 if _<9 else 24 if _<19 else 10
  blocks.extend(pool[j:j+size] for j in range(0,len(pool),size))
 rng.shuffle(blocks)
 plan=[]
 for b in blocks:
  for j,i in enumerate(b):
   y=meta[i-1][4];opts=[v for v in b[j+1:]+b[:j] if meta[v-1][4]!=y]
   if not opts:opts=[v for v in groups[int(meta[i-1][2]*1.5)] if meta[v-1][4]!=y]
   if not opts:opts=[next(v for v in sorted(ids) if meta[v-1][4]!=y)]
   plan.append((i,opts[0]))
 cfg=dict(seed=3501,method='C1 conditional teacher forced nll, duration-bin random other recording, distinct normalized text; natural log/token',model=md['adapter'],script=a.sha(__file__),utils=a.sha('adapt.py'),ids=a.sha(A/'train.ids'),plan=hashlib.sha256(str(plan).encode()).hexdigest())
 if (W/'config.json').exists():assert a.read_obj(W/'config.json')==cfg
 else:a.atomic(W/'config.json',cfg)
 return rows,meta,blocks,dict(plan)
@torch.inference_mode()
def ce(w,rows):
 batch,labels,_=a.collate(w,rows,'Tiantai','cuda',torch.bfloat16)
 active=labels[:,1:]!=-100
 m=w.model.thinker
 hook=m.lm_head.register_forward_pre_hook(lambda head,args:(args[0][:,:-1][active],))
 try:logits=m(**batch,use_cache=False).logits
 finally:hook.remove()
 y=labels[:,1:][active]
 nll=F.cross_entropy(logits.float(),y,reduction='none')
 assert torch.isfinite(nll).all()
 return [t.numpy() for t in nll.cpu().split(active.sum(1).tolist())]
def main():
 st=time.time();rows,meta,blocks,other=config(); cache=W/'scores.jsonl'
 sums=defaultdict(list); used=set()
 def add(x):
  assert x[0] not in used and x[1]==other[x[0]]
  used.add(x[0]);sums[rows[x[0]][1]].append(x[2:7])
 if cache.exists():
  for x in map(json.loads,cache.open()):add(x)
 print('[START]',len(rows),len(used),'resume',flush=True)
 w=load(MODEL);a.fast_audio(w);w.model.requires_grad_(False).eval()
 start=time.time(); n0=len(used); report=start-100
 def run(ids):
  try:
   real=[rows[i] for i in ids]
   wrong=[(*rows[other[i]][:3],rows[i][3]) for i in ids]
   r=ce(w,real);f=ce(w,wrong)
  except torch.cuda.OutOfMemoryError:
   if len(ids)==1:raise
   r=f=None
  if r is None:
   torch.cuda.empty_cache();mid=len(ids)//2
   return run(ids[:mid])+run(ids[mid:])
  out=[]
  for i,t,u in zip(ids,r,f):
   assert len(t)==len(u)>1
   v=t[:-1];d=u[:-1]-v
   out.append([i,other[i],round(float(v.mean()),5),round(float(d.mean()),5),round(float(t[-1]),5),round(float((v>=4).mean()),4),len(v),
               [round(float(j),3) for j in v],[round(float(j),3) for j in d]])
  return out
 with cache.open('a') as out:
  for block in blocks:
   b=[i for i in block if i not in used]
   if not b:continue
   z=run(b)
   for x in z:add(x);out.write(json.dumps(x,separators=(',',':'))+'\n')
   out.flush();now=time.time()
   if now-report>22 or len(used)==len(rows):
    sps=(len(used)-n0)/max(.1,now-start);report=now
    stats=dict(run='R03_signal',step=len(used),total=len(rows),status='完成' if len(used)==len(rows) else '评估',ts=now,eta=(len(rows)-len(used))/sps,sps=sps,peak=round(torch.cuda.max_memory_allocated()/2**20))
    a.atomic(P('state/progress.json'),stats)
    with (W/'metrics.jsonl').open('a') as f:print(json.dumps(stats),file=f)
    print('[PROGRESS]',len(used),len(rows),round(sps,1),round(stats['eta']),stats['peak'])
    agg={}
    for k,l in sums.items():
     q=np.array(l);agg[k]=dict(n=len(l),p10_50_90=np.percentile(q[:,:4],[10,50,90],axis=0).round(4).tolist(),counter_wins=int((q[:,1]<0).sum()))
    a.atomic(W/'summary.json',dict(state=stats,columns=['body_nll','gain_nats','eos_nll','high_nll_frac'],groups=agg))
  os.fsync(out.fileno())
 assert len(used)==len(rows)
 print('[DONE]',len(used),a.sha(cache),round(time.time()-st))
if __name__=='__main__':main()
