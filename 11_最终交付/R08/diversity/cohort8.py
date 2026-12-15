"""Controlled variants of gridB. Only the original training sampler is changed.
No validation examples or evaluation outputs are used by the training process.
"""
import sys,os,hashlib,json,time,math,random
from pathlib import Path
from collections import defaultdict, Counter
HERE=Path(__file__).resolve().parent
G=HERE.parent/'rival/grid8'
sys.path[:0]=[str(G),str(HERE.parent/'core')]
from gridtrain8 import Grid, episode, load, save, digest, D, nn
from dialoggrid8 import Mixed
import torch,numpy as np

LIMITS={'tiny':1024,'middle':12288,'fixed':None,'reference':None}
CHECKS=(500,2000,4000)
SEED=8079
BATCH=144
STEPS=4000
ORIGIN={'steps':4000,'batch':144,'seed':8079,'base':'hearB','kind':'mixed',
 'source':'377d5440713a7b733929f88298c6152419ea2fc774867eabb37585dbcb3281a4',
 'script':'7d683af9a5f603666d3d01e9391f8bbd8b9105a4b754817478d7a558173e9db5',
 'sampler':'b86c63ab8d351f4b021f5c0cf4160a7bfb77506d34d27ba17b182c047b3ca041',
 'encoder':'9c73aee85c6b44f42085162a7f02aa62cdf788f470ff1955ba060b6146b381dc'}

def sealed():
 for key,p in [('source',G/'gridnet8.py'),('script',G/'gridtrain8.py'),('sampler',G/'dialoggrid8.py'),('encoder',D/'hearB.pt')]:
  assert digest(p)==ORIGIN[key]
 original=load(G/'gridB.pt')
 assert original['spec']==ORIGIN and original['j']==4000
 return {p:digest(HERE/p) for p in ['cohort8.py','design.md']}

def frozen(path,text):
 x=text.encode('utf8')
 if path.is_file():assert path.read_bytes()==x
 else:
  with path.open('xb') as f:f.write(x)
 return digest(path)
def output(name,data):
 return frozen(HERE/name,json.dumps(data,ensure_ascii=False,allow_nan=False,indent=1,sort_keys=True)+'\n')
def h(s):return hashlib.sha256(s.encode('utf8')).digest()
def member(s):return h('R08-dictionary-experiment-v1|'+s)

def make_pools(data):
 # Nested, stratified subsets of the ACTUAL trainable classes, not the full nominal plan.
 groups=defaultdict(list)
 for w in data.lex:
  groups[(min(5,len(w)),int(w in data.real),int(w in data.crop))].append(w)
 order={k:sorted(arr,key=member) for k,arr in groups.items()}
 total=len(data.lex)
 masks={}
 for arm,cap in LIMITS.items():
  if cap is None:
   masks[arm]=set(data.lex);continue
  counts={k:len(v)*cap//total for k,v in groups.items()}
  additions=sorted(groups,key=lambda k:(-(cap*len(groups[k])%total),k))
  for k in additions[:cap-sum(counts.values())]:counts[k]+=1
  masks[arm]={w for k,v in order.items() for w in v[:counts[k]]}
  assert len(masks[arm])==cap
 assert masks['tiny']<masks['middle']<masks['fixed']==masks['reference']
 return masks

def allowed(selection,seq):
 return [w for w in seq if w in selection]
def suppress(text,words):
 # Same rule as Mixed.choose. Recalculate the skip set for the substituted sentence.
 batch=len(words);lut={w:i for i,w in enumerate(words)}
 mask=np.zeros((batch,batch),bool)
 for i,s in enumerate(text):
  for n in range(1,min(8,len(s))+1):
   for j in range(len(s)+1-n):
    k=lut.get(s[j:j+n])
    if k is not None and k!=i:mask[i,k]=True
 return mask

class Intervention(Mixed):
 def __init__(self,arm,device='cuda'):
  assert arm in LIMITS
  super().__init__('hearB',device)
  self.arm=arm
  masks=make_pools(self)
  keep=masks[arm]
  self.lex=allowed(keep,self.lex);self.full=allowed(keep,self.full)
  self.one=allowed(keep,self.one);self.clips=allowed(keep,self.clips)
  self.vocab=set(self.lex)
  self.real={k:v for k,v in self.real.items() if k in keep}
  self.crop={k:v for k,v in self.crop.items() if k in keep}
  self.peers={c:allowed(keep,arr) for c,arr in self.peers.items()}
  assert len(self.full)>=BATCH//8 and len(self.one)>=BATCH//40 and len(self.clips)>=BATCH
  assert self.vocab==keep==set(self.real)|set(self.crop)
  assert set(self.full+self.one)==set(self.real) and set(self.clips)==set(self.crop)
  assert all(w in keep for arr in self.peers.values() for w in arr)
  assert all(self.peers[w[0]] and self.peers[w[-1]] for w in keep)
  self.query_of=np.full(len(self.loc),-1,dtype=np.int32)
  self.lex_of=np.full(len(self.loc),-1,dtype=np.int32)
  for code,w in enumerate(self.lex):
   for options in (self.real.get(w,()),self.crop.get(w,())):
    for start,ids in options:
     self.query_of[start:start+len(ids)]=ids
     self.lex_of[start:start+len(ids)]=code
  self.data=dict(classes=len(keep),whole=len(self.real),single=len(self.one),multi=len(self.full),
      crop=len(self.clips),codes=int((self.query_of>=0).sum()),lexicon=h('\t'.join(sorted(keep))).hex())
  print('[POOL]',arm,self.data)
  self.fixed={}
  self.history=np.full((STEPS,BATCH),-1,dtype='int32')
  self.control=np.full_like(self.history,-1) if arm=='fixed' else None
 def choose(self,seed,batch):
  j=seed-SEED*1131357
  assert 0<=j<STEPS and batch==BATCH
  ix,skip,words=super().choose(seed,batch)
  assert len(set(words))==batch and self.vocab.issuperset(words)
  if self.arm=='fixed':
   self.control[j]=ix
   ix=[self.fixed.setdefault(w,c) for w,c in zip(words,ix,strict=True)]
   assert np.array_equal(self.lex_of[self.control[j]],self.lex_of[ix])
   skip=suppress([self.text[i] for i in self.query_of[ix]],words)
  self.history[j]=ix
  assert self.query_of[ix].min()>=0
  if j%503==0:
   assert all(self.lex[e]==w for e,w in zip(self.lex_of[ix],words,strict=True))
   assert all(w in self.text[i] for i,w in zip(self.query_of[ix],words,strict=True))
   assert np.array_equal(skip,suppress([self.text[i] for i in self.query_of[ix]],words))
  return ix,skip,words
 def restore(self,z):
  n=z['j'];self.history[:n]=z['history'].numpy()
  assert self.history[:n].min()>=0
  if self.arm=='fixed':
   self.control[:n]=z['control'].numpy()
   assert np.array_equal(self.lex_of[self.control[:n]],self.lex_of[self.history[:n]])
   for i in np.unique(self.history[:n]):
    w=self.lex[self.lex_of[i]]
    assert w not in self.fixed
    self.fixed[w]=int(i)
 def backup(self,j):
  obj={'history':torch.from_numpy(self.history[:j].copy())}
  if self.arm=='fixed':obj['control']=torch.from_numpy(self.control[:j].copy())
  return obj
 def exposure(self,codes):
  assert (codes>=0).all()
  aid=self.loc.detach().cpu().numpy()[codes]
  keys=self.lex_of[codes];qid=self.query_of[codes];sid=aid[...,0]
  assert keys.min()>=0 and qid.min()>=0
  def stats(k):
   idx=codes[:k];tid=keys[:k]
   terms,occ=np.unique(tid,return_counts=True)
   variants=np.unique(idx)
   _,n_pairs=np.unique(self.lex_of[variants],return_counts=True)
   return {'steps':k,'draws':int(idx.size),'terms':len(terms),'classes_multiple_pairs':int((n_pairs>1).sum()),
    'pairs':len(variants),'keys':len(np.unique(sid[:k])),'utterances':len(np.unique(qid[:k])),
    'whole_draws':int((sid[:k]>=90000).sum()),'draws_per_class_p10_p50_p90':np.quantile(occ,[.1,.5,.9]).tolist(),
    'order':hashlib.sha256(tid.tobytes()).hexdigest()}
  return [stats(j) for j in CHECKS]

def train(arm):
 assert arm in {'tiny','middle','fixed'}
 os.umask(0o077);torch.set_num_threads(2)
 torch.set_float32_matmul_precision('high')
 torch.cuda.set_per_process_memory_fraction(min(.32,9.7*1024**3/torch.cuda.get_device_properties(0).total_memory))
 proofs=sealed()
 tic=time.monotonic()
 torch.manual_seed(SEED)
 data=Intervention(arm)
 spec=dict(control=ORIGIN,proofs=proofs,arm=arm,inputs=data.data)
 model=Grid().cuda()
 params=list(model.parameters())
 opt=torch.optim.AdamW(params,lr=.001,fused=True,weight_decay=.05)
 resume=HERE/(arm+'.resume');start=0
 if resume.exists():
  z=load(resume);assert z['spec']==spec
  model.load_state_dict(z['net']);opt.load_state_dict(z['opt']);start=z['j'];data.restore(z);del z
 n=sum(p.numel() for p in params)
 assert n==622514
 print('[INIT]',arm,n,start)
 stats=[]
 for j in range(start,STEPS):
  seed=SEED*1131357+j;torch.manual_seed(seed)
  d=data.batch(seed,BATCH,True)
  with torch.autocast('cuda',dtype=torch.bfloat16):
   loss,info=episode(model,d)
  opt.zero_grad(set_to_none=True);loss.backward()
  opt.param_groups[0]['lr']=.00125*min(1.,(j+1)/110)*(.06+.94*.5*(1+math.cos(math.pi*j/STEPS)))
  nn.utils.clip_grad_norm_(params,2.,error_if_nonfinite=True)
  opt.step()
  stats.append(torch.stack(info))
  if not j or (j+1)%200==0:
   a=torch.stack(stats).mean(0).tolist();stats=[]
   print('[STEP]',arm,j+1,[round(v,4) for v in a],round(time.monotonic()-tic,2),torch.cuda.max_memory_allocated()//1048576)
  if (j+1)%500==0 or j==99:
   state=dict(net=model.state_dict(),spec=spec,j=j+1)
   if j+1 in CHECKS:
    target=HERE/f'{arm}-{j+1}.pt'
    if target.exists():
     prev=load(target)
     assert prev['spec']==spec and all(torch.equal(prev['net'][k],v.cpu()) for k,v in state['net'].items())
    else:save(state,target)
   save(dict(**state,opt=opt.state_dict(),**data.backup(j+1)),resume)
 exposure=data.exposure(data.history)
 log=dict(spec=spec,exposure=exposure)
 if arm=='fixed':
  control=data.exposure(data.control)
  assert [v['order'] for v in exposure]==[v['order'] for v in control]
  assert all(v['pairs']==v['terms'] for v in exposure)
  log['reference']=control
 print('[DONE]',arm,round(time.monotonic()-tic,3),output(arm+'.audit.json',log))
if __name__=='__main__':train(sys.argv[1])

