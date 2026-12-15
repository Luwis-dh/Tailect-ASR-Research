"""Full epoch on audited train rows + constrained complete joins. No dev messages used for updates."""
import random,sys,hashlib,collections
from pathlib import Path as P
import numpy as np
import r3_train as e
from r3_censor_audit import end
from r3_phase import pads
a=e.a
rp=e.rp
seq=rp.schedule
SEED=37401
def cover(rows,meta,n,seed):
 assert len(rows)==125609 and n==128000 and seed==SEED
 rng=random.Random(seed+45)
 plan=[]
 for i in sorted(rows):
  assert meta[i-1][0]==i
  t=meta[i-1][2]
  speed=rng.choice((94,97,103,106)) if t<26 and rng.random()<.26 else 100
  snr=rng.choice((18,23,28,33)) if rng.random()<.125 else 0
  plan.append(['single',[i],[],speed,snr,rng.getrandbits(32) if snr else 0])
 # Independent draw for joins, excluding no trained singletons.
 others,_=seq(rows,meta,16384,seed+1)
 pool=[x for x in others if len(x[1])>1]
 assert len(pool)>=n-len(plan)
 plan.extend(pool[:n-len(plan)])
 rng.shuffle(plan)
 assert len(plan)==n and collections.Counter(x[1][0] for x in plan if x[0]=='single')==collections.Counter(rows.keys())
 return plan,dict(collections.Counter(x[0] for x in plan))
def edges(i,d):
 # Fewer pads than E3. Always keep the original waveform intact.
 return pads(i,d) if (-i)%2==0 else (0,0)
class Full(e.Study):
 def make_data(self,args):
  assert self.name=='R02_C1' and self.arm=='ce' and args.steps==4000
  assert rp.schedule is seq
  try:
   rp.schedule=cover
   data,s=super().make_data(args)
  finally:rp.schedule=seq
  assert s['unique']==125609 and s['units']==128000
  self.censored={i for i,r in self.byid.items() if r[1]=='luyin' and len(r[3].strip())==20 and not end(r[3].strip())}
  affected=[x for x in self.plan if x[1][-1] in self.censored]
  assert len(self.censored)==len(affected)==281 and all(len(x[1])==1 for x in affected)
  z=[edges(r[0],a.DUR[r[0]]) for r in data['train']]
  s.update(extension=a.sha(__file__),untrusted_stop=len(affected),silence_n=sum(x+y>0 for x,y in z),
    pad_seconds=sum(x+y for x,y in z)/16000,pad_schedule=hashlib.sha256(a.encode(z).encode()).hexdigest(),
    mask_hash=hashlib.sha256(a.encode(sorted(self.censored)).encode()).hexdigest(),
    deps={t:a.sha(t) for t in ('r3_censored.py','r3_phase.py','r3_censor_audit.py','R02_metrics.py')},
    input_hours=sum(a.DUR[r[0]] for r in data['train'])/3600)
  if not self.out.name.startswith('R03_E4check'):
   assert s==a.read_obj(P('runs/R03_E4check/summary.json'))
  print('[COVER]',s['input_hours'],s['untrusted_stop'],s['silence_n'],s['pad_seconds'],s['pad_schedule'])
  return data,s
 def factors(self,rows,labels):
  w,b=super().factors(rows,labels)
  assert not b
  j=0
  for r,y in zip(rows,labels,strict=True):
   j+=sum(t!=-100 for t in y)
   if r[2][1][-1] in self.censored:w[j-1]=0.
  assert j==len(w)
  return w,b
 def audio(self,r):
  x=super().audio(r)
  if r[0]>0:return x
  l,h=edges(r[0],a.DUR[r[0]])
  if not l+h:return x
  y=np.pad(x,(l,h))
  assert len(y)==len(x)+l+h and len(y)<=480000
  return y
def check():
 import argparse
 out=P('runs/R03_E4check')
 out.mkdir(mode=0o700)
 cfg=a.read_obj(P('runs/R03_E0/config.json'))
 a.DUR={v[0]:v[2]for v in a.read_obj(P('runs/R02_audit/train_private.json'))}
 args=argparse.Namespace(**dict(cfg['args'],steps=4000,seed=SEED,out=str(out),resume=None))
 p=Full('ce','R02_C1',SEED)
 data,s=p.make_data(args)
 rows=data['train']
 a.FIXED_SIZE=32
 order=a.sample_at(rows,0,len(rows),SEED,{})
 assert len({r[0] for r in order})==128000
 for i in (800,1600,2400,3200):
  assert a.sample_at(rows,i*32,32,SEED,{})==order[i*32:(i+1)*32]
 cohort=sorted(rows,key=lambda r:-a.DUR[r[0]])[:64]+rows[::241]+[r for r in rows if r[2][1][-1] in p.censored]
 for r in cohort:
  y=p.audio(r)
  x=e.Study.audio(p,r)
  l,h=edges(r[0],a.DUR[r[0]])
  assert np.array_equal(x,y[l:l+len(x)]) and not y[:l].any() and not y[l+len(x):].any()
  z=([-100,831,38,151645],)
  assert p.factors([r],z)==([1.,1.,0. if r[2][1][-1] in p.censored else 1.],[])
 assert all(np.array_equal(p.audio(r),p.orig_audio(r)) for r in data['validation'][:12])
 a.atomic(out/'summary.json',s)
 print('[CHECK]',len(cohort),s['counts'],s['unique'],s['schedule'])
if __name__=='__main__':
 assert __debug__
 if '--pretest' in sys.argv:check()
 else:raise SystemExit(Full('ce','R02_C1',SEED).run())