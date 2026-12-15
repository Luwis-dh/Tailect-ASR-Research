"""Two continuations from exactly the same trained detector.
Half of a hard batch consists of explicitly paired words differing in one position.
Every positive retains one genuine support and an unrelated group and full sentence.
Spelling and order guide training only. Never feed the letters to the detector."""
from unittrain8 import *
from word8 import Alphabet
from torch.nn import functional as F
from collections import Counter,defaultdict
import random
class Paired(Corpus):
 def __init__(self,paired):
  super().__init__('joined')
  self.paired=paired;self.bank=defaultdict(list)
  if not paired:return
  from dialogue8 import out,outpath
  tasks=load(out('hearB'),mmap=True)
  c=len(load(outpath('hearB',90000,817),mmap=True)['refs'])
  source={}
  for w,options in tasks['tasks'].items():
   for k,j,occ in options:
    code=j if j>=0 else c-1-j
    assert source.setdefault(code,k)==k
  self.refid=source;self.locref=self.loc[:,0].cpu().tolist()
  state,g,lookup=getfit('hearB');self.wave=[z['sha'] for z in g]
  del tasks
  self.trials=0
  self.alphabet=Alphabet()
  self.candidates=[w for w in self.clips if len(w) in (2,3)]
  for w in self.lex:
   if len(w) in (2,3):
    for p in range(len(w)):self.bank[self.root(w,p)].append(w)
  self.ranged={w:[p for p in range(len(w)) if len(self.bank[self.root(w,p)])>1] for w in self.candidates}
  self.candidates=[w for w in self.candidates if self.ranged[w]]
  print('[PAIRS8]',len(self.candidates),Counter(map(len,self.candidates)),len(self.bank))
 @staticmethod
 def root(w,p):return (p,w[:p],w[p+1:])
 def choose(self,seed,batch):
  if not self.paired:return super().choose(seed,batch)
  assert batch%8==0
  rng=random.Random(seed)
  # Start with batch/4 unordered pairs. Both sides will be used as true queries.
  # Choose positions without using their incidence in any test or development set.
  pairs=[];occupied=set();nearby=left=0
  for i in range(6*batch):
   w=rng.choice(self.candidates)
   if w in occupied:continue
   p=rng.choice(self.ranged[w]);alts=self.bank[self.root(w,p)]
   options=[s for s in rng.sample(alts,min(len(alts),24)) if s!=w and s not in occupied]
   if not options:continue
   # Half of the time, favor a letter known to confuse the training CTC head.
   # No claim that ordinary Mandarin spelling determines local pronunciation.
   v=max(options,key=lambda q:self.alphabet.similar(q[p],w[p])) if rng.random()<.5 else options[0]
   assert len(w)==len(v) and sum(u!=z for u,z in zip(w,v))==1
   left+=int(p==0);nearby+=int(self.alphabet.similar(v[p],w[p])>0)
   occupied.update((w,v));pairs.extend((w,v))
   if len(pairs)==batch//2:break
  assert len(pairs)==batch//2
  flag={w:int(w in self.real and (w not in self.crop or rng.random()<.60)) for w in pairs}
  for choices,n in [(self.full,batch//8),(self.one,batch//40)]:
   for s in rng.sample(choices,min(n,len(choices))):flag.setdefault(s,1)
  for s in rng.sample(self.clips,2*batch):
   if len(flag)==batch:break
   flag.setdefault(s,0)
  assert len(flag)==batch
  words=list(flag);ix=[];texts=[];qref=[]
  for j,(w,real) in enumerate(flag.items()):
   for trial in range(7):
    start,group=rng.choice(self.real[w] if real else self.crop[w]);k=rng.randrange(len(group));t=self.text[group[k]]
    if j>=len(pairs) or words[j^1] not in t:break
   ix.append(start+k);texts.append(t);qref.append(group[k])
  allowed=np.zeros((batch,batch),bool);lut={w:i for i,w in enumerate(words)}
  for i,s in enumerate(texts):
   for n in range(1,min(len(s),8)+1):
    for j in range(len(s)+1-n):
     k=lut.get(s[j:j+n])
     if k is not None and k!=i:allowed[i,k]=True
  origins=[self.refid[self.locref[i]] for i in ix]
  for j,a in enumerate(qref):
   for l,e in enumerate(origins):
    if self.wave[e]==self.wave[a] or self.text[e]==self.text[a]:
     assert j!=l
     allowed[j,l]=True
  self.trials+=1
  self.details=(left,nearby,int(allowed[np.arange(batch//2),np.arange(batch//2)^1].sum()))
  return ix,allowed,words
def contrary(net,batch):
 r,x,m,loc,skip,words=batch
 n=len(r)//2;ix=torch.arange(n,device=r.device)
 # A second view of these same observations, with independent dropout. Only compare
 # in the neighborhood of the forced training timestamp. A distant coincidental
 # high score in the recording cannot hide a local confusion here.
 q=net.search(x[:n],m[:n]);k=net.key(r[:n])
 pairs=torch.stack([ix,ix^1],dim=1)
 a=q[0][:,None,:,:,None,:]
 f=k[0][pairs].permute(0,1,3,2,4).unsqueeze(2)
 img=(a*f).sum(-1)
 bg=q[1][:,None,:].expand(-1,2,-1).flatten(0,1)
 fg=k[1].mean(1)[pairs].flatten()
 mask=m[:n,None].expand(-1,2,-1)
 score=net.decide(img.flatten(0,1),bg,fg,mask.flatten(0,1)).view(n,2,-1)
 dis=(torch.arange(score.shape[-1],device=r.device)[None,:]-loc[:n,None]).abs()
 peak=score.masked_fill(dis[:,None]>2,-30.).amax(-1)
 valid=~skip[ix,ix^1]
 gap=peak[:,0]-peak[:,1]
 objective=(F.softplus(2.-gap)+.40*F.softplus(peak[:,1]))*valid
 return objective.sum()/valid.sum().clamp_min(1),torch.stack([valid.float().mean(),(gap>0).float().mean(),gap.mean().detach(),peak[:,1].mean().detach()])
def train(name,paired,steps=1800,batch=144,seed=8662):
 torch.set_num_threads(2);torch.set_float32_matmul_precision('high');torch.cuda.set_per_process_memory_fraction(.42)
 tic=time.monotonic();torch.manual_seed(seed)
 base=D/'unitjoined.pt';z=load(base);assert z['step']==4000 and z['spec']['mode']=='joined'
 ds=Paired(paired)
 net=Grid(dim=1024);net.load_state_dict(z['net']);net.cuda()
 spec=dict(z['spec'],steps=steps,seed=seed,batch=batch,paired=paired,parent=digest(base),code=digest(Path(__file__)),
    extra=[digest(D/'hearB_confusions.json'),digest(D/'outline8.json'),digest(R/'core/word8.py')])
 f=D/(name+'.resume');params=list(net.parameters())
 opt=torch.optim.AdamW(params,lr=.00028,fused=True,weight_decay=.04);start=0
 if f.is_file():
  u=load(f);assert u['spec']==spec
  net.load_state_dict(u['net']);opt.load_state_dict(u['opt']);start=u['step'];del u
 print('[CONTINUE8]',name,start,steps,torch.cuda.memory_allocated()//1048576)
 acc=[];meta=[]
 for j in range(start,steps):
  s=seed*1131357+j;torch.manual_seed(s)
  xb=ds.batch(s,batch,True)
  with torch.autocast('cuda',dtype=torch.bfloat16):
   risk,stats=episode(net,xb)
   if paired:
    local,more=contrary(net,xb);loss=risk+.48*local
    stats.extend([local.detach(),*more.detach()]);meta.append(ds.details)
   else:loss=risk
  opt.zero_grad(set_to_none=True);loss.backward()
  opt.param_groups[0]['lr']=.00028*min(1.,(j+1)/60)*(.06+.94*.5*(1+math.cos(math.pi*j/steps)))
  torch.nn.utils.clip_grad_norm_(params,2.,error_if_nonfinite=True);opt.step();acc.append(torch.stack(stats))
  if j==0 or (j+1)%150==0 or j+1==steps:
   vals=[round(v,4) for v in torch.stack(acc).mean(0).tolist()];acc=[]
   facts=list(map(int,np.sum(np.array(meta),0))) if meta else [];meta=[]
   print('[PAIR8]',name,j+1,vals,facts,round(time.monotonic()-tic,2),torch.cuda.max_memory_allocated()//1048576)
  if (j+1)%450==0 or j+1 in (100,steps):
   u=dict(net=net.state_dict(),spec=spec,step=j+1);save(dict(**u,opt=opt.state_dict()),f)
   if j+1 in (steps//2,steps):save(u,D/f'{name}-{j+1}.pt')
   if j+1==steps:save(u,D/(name+'.pt'))
def smoke():
 torch.manual_seed(348);torch.set_num_threads(2)
 net=Grid(dim=1024);n=8
 r=torch.randn(n,16,1024);x=torch.randn(n,27,1024);m=torch.ones(n,27,dtype=torch.bool)
 b=(r,x,m,torch.full((n,),11),torch.zeros(n,n,dtype=torch.bool),[])
 v,stats=contrary(net,b);v.backward()
 assert torch.isfinite(stats).all() and torch.isfinite(v)
 print('[SYNTHETIC-PAIR8]',float(v.detach()),stats.tolist())
if __name__=='__main__':
 if sys.argv[1]=='check':smoke()
 else:
  assert sys.argv[1] in ('edgeGrid','keepGrid')
  train(sys.argv[1],sys.argv[1]=='edgeGrid')
