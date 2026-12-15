"""Teach an ASR model to interpret time-locked vocabulary memories.
All cues are hidden if even a distractor shares the waveform or complete normalized script.
Only labels in training are synthetic in the renaming arm. Real voices and gaps stay unmodified.
"""
import argparse,math,time,random,sys,os,resource
import torch,numpy as np
from torch.nn import functional as F
from mem8 import Learner,model,EOS,D,R,sha
from filter8 import safe,blocklist,fingerprint
from voice8 import hidden,prefix
from pack8 import path8,planpath,load,save,select,C,GRIDS
class Lessons:
 def __init__(self,n,tok):
  p=load(planpath(n))
  g,_=select(['learn','augment'])
  self.blocked=blocklist();self.blocked_swaps=0
  self.skip=set()
  reasons={}
  for ix,row in enumerate(p['rows']):
   a=g[row['q']]
   for w,i,k in p['context'][row['bank']]:
    bad='source' if g[i]['sha']==a['sha'] else ('text' if g[i]['ref']==a['ref'] else '')
    if bad:self.skip.add(ix);reasons[bad]=reasons.get(bad,0)+1
  print('[HIDDEN]',len(self.skip),reasons)
  self.rows=p['rows'];self.tapes=[];self.words=[];self.records=[]
  v=set()
  for j in range(0,n,128):
   d=load(path8(n,j),mmap=True)
   if not j:self.spec=d['spec']
   assert self.spec==d['spec']
   assert d['ids']==[self.rows[k]['id'] for k in range(j,j+128)]
   self.tapes.extend(list(d['audio'].split(d['frames'])))
   words=d['words'];v.update(words)
   charts=[]
   for typ in ['','a']:
    charts.append([[(int(t),words[r],f) for t,r,f in zip(pt,px,pv)] for pt,px,pv in zip(d[typ+'pos'].tolist(),d[typ+'pick'].tolist(),d[typ+'v'].tolist())])
   for i,(real,alt) in enumerate(zip(*charts)):
    row=self.rows[j+i]
    text=g[row['q']]['text'];assert text[row['l']:row['r']]==row['label']
    if j+i in self.skip:real=[];alt=[]
    self.records.append((real,alt,text))
  self.names=sorted(t for t in v if 2<=len(t)<=4)
  self.tok=tok;self.char={t:tok.encode(t,add_special_tokens=False) for t in sorted(v)}
  self.real=tok([r[-1] for r in self.records],add_special_tokens=False).input_ids
  print('[LESSONS]',len(self.records),len(v),len(self.names),self.spec,'raw',sum(len(u) for u in self.tapes))
 def single(self,i,rng,alias=.37,drop=.055):
  r=self.rows[i];real,alt,text=self.records[i]
  replace=rng.random()<alias
  raw=real if not replace else alt
  clear=rng.random()<drop
  if i in self.skip:clear=True
  actual=False;label=r['label'];items=[];span=None;target=text
  order=rng.random();limit=6 if order>.13 else rng.randint(1,5)
  if not clear:
   for when,w,data in raw[:limit]:
    if replace:
     new=rng.choice(self.names)
     while new in text or new==w:new=rng.choice(self.names)
     if r['guided'] and w==label and abs(when-r['t'])<=4:
      for trial in range(80):
       target=text[:r['l']]+new+text[r['r']:]
       if new not in text and new!=w and safe(target,self.blocked):break
       self.blocked_swaps+=1
       new=rng.choice(self.names)
      else:raise RuntimeError('no collision-free substitution')
      actual=True
      span=(r['l'],r['l']+len(new));label=new
     key=new
    else:
     if r['guided'] and w==label and abs(when-r['t'])<=4:span=r['l'],r['r']
     key=w
    items.append((when,self.char[key],data))
  tail=(self.tok.encode(target,add_special_tokens=False) if actual else self.real[i])+[EOS]
  weight=[1.]*len(tail)
  if span is not None:
   # BPE may span the edit boundary. A right tail of one token also receives credit.
   l=max(0,len(self.tok.encode(target[:span[0]],add_special_tokens=False))-1)
   h=min(len(tail),len(self.tok.encode(target[:span[1]],add_special_tokens=False))+1)
   weight[l:h]=[2.45 if actual else 1.7]*(h-l)
  return self.tapes[i],items,tail,weight,actual,bool(span),clear,replace
 def orders(self,epoch,size,seed):
  r=random.Random(seed+epoch*23869)
  order=sorted(range(len(self.tapes)),key=lambda i:len(self.tapes[i])*r.uniform(.81,1.19))
  groups=[order[i:i+size] for i in range(0,len(order),size)]
  r.shuffle(groups);return groups
def run(c):
 torch.set_num_threads(2);torch.manual_seed(c.seed)
 torch.cuda.set_per_process_memory_fraction(.495)
 tic=time.time();e=model('v51');prefix(e)
 l=Learner(e,c.rank,c.layers)
 ds=Lessons(c.samples,l.tok)
 params=l.p
 groups=[dict(params=[p for n,p in params.items() if n.startswith('encoder.')],lr=.001,base=.001),
         dict(params=[p for n,p in params.items() if not n.startswith('encoder.')],lr=c.lr,base=c.lr)]
 opt=torch.optim.AdamW(groups,fused=True,weight_decay=.015)
 spec=dict(omit='same_pcm_or_same_script_any',omitted=len(ds.skip),engine='v51',lessons=ds.spec,adapter=l.spec,alias=c.alias,seed=c.seed,layout=c.layout,n=c.steps,
           count=c.samples,batch=c.batch,drop=c.drop,lr=c.lr,program=sha(__file__),arch=sha(R/'core/mem8.py'))
 spec.update(blocked=fingerprint(ds.blocked),filter=sha(R/'core/filter8.py'))
 savepoint=D/(c.name+'.resume');start=0
 if savepoint.exists():
  old=load(savepoint);assert old['spec']==spec
  l.restore(old['state']);opt.load_state_dict(old['opt']);start=old['step']
  del old
 print('[INIT]',c.name,spec,'step',start,'parameters',sum(x.numel() for x in params.values()),'RSS',resource.getrusage(resource.RUSAGE_SELF).ru_maxrss//1024)
 acts=[0,0,0,0];acc=[];epoch=-1;sp=0;ticks=time.time()
 for j in range(start,c.steps):
  ep,ii=divmod(j,(c.samples+c.batch-1)//c.batch)
  if ep!=epoch:order=ds.orders(ep,c.batch,c.seed);epoch=ep
  rng=random.Random(j+17*c.seed)
  xs=[ds.single(i,rng,c.alias,c.drop) for i in order[ii]]
  tt,plans,tails,weights,*counts=zip(*xs)
  x=l.merge(tt,plans,c.layout);h,y=hidden(l.t,x,tails)
  w=torch.tensor(sum(weights,[]),device='cuda')
  for k,g in enumerate(counts):acts[k]+=sum(g)
  loss=0;pred=0
  for i in range(0,len(h),145):
   z=l.t.lm_head(h[i:i+145]).float();label=y[i:i+145]
   loss=loss+(w[i:i+145]*F.cross_entropy(z,label,reduction='none')).sum()
   pred=pred+(z.argmax(-1)==label).float().sum()
  loss=loss/w.sum()
  opt.zero_grad(set_to_none=True);loss.backward()
  warm=min(1.,(j+1)/75)*(.12+.88*.5*(1+math.cos(math.pi*j/c.steps)))
  for group in opt.param_groups:group['lr']=group['base']*warm
  gn=torch.nn.utils.clip_grad_norm_(list(params.values()),1.,error_if_nonfinite=True);opt.step()
  acc.append(torch.stack([loss.detach(),gn,pred/len(y)]))
  if j%25==0 or (j+1)%100==0 or j==c.steps-1:
   print('[MEM]',j+1,[round(a,4) for a in torch.stack(acc).mean(0).tolist()],acts,'s',round(time.time()-ticks,2),'peak',torch.cuda.max_memory_allocated()//1048576,'reserved',torch.cuda.max_memory_reserved()//1048576)
   acc=[]
  final=j+1==c.steps
  if j+1 in (25,100,c.steps//2,c.pause) or (j+1)%200==0 or final:
   record=dict(state=l.store(),spec=spec,step=j+1)
   save(dict(**record,opt=opt.state_dict()),savepoint)
   if j+1 in (100,c.steps//2,400,c.pause) or final:save(record,D/(c.name+'-'+str(j+1)+'.pt'))
   if final:save(record,D/(c.name+'.pt'))
   if j+1==c.pause:break
 print('[END]',j+1,round(time.time()-tic,2),sha(savepoint),'rejected',ds.blocked_swaps)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('name')
 for name,typ,default in [('samples',int,16384),('rank',int,8),('layers',int,22),('seed',int,88311),('steps',int,1600),('lr',float,.000125),('layout',str,'inline'),('alias',float,.37),('drop',float,.055),('batch',int,10),('pause',int,-1)]:p.add_argument('--'+name,type=typ,default=default)
 run(p.parse_args())
