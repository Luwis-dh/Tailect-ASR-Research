"""Controlled 64-word experiments. One original sound per term, no CTC supervision.
Only requested word tokens contribute to the language objective on synthetic utterances."""
from learn6 import *
from scipy.signal import resample_poly
def wordrange(y):
 a=np.sqrt(np.mean(np.pad(y,(0,-len(y)%320)).reshape(-1,320)**2,1))
 i=np.flatnonzero(a>max(a.max()*.07,.0005))
 return (max(0,i[0]*320-640),min(len(y),i[-1]*320+960)) if len(i) else (0,len(y))
def render(w,q,r,slot,seed):
 rng=np.random.default_rng(seed)
 def gain(x):
  x=x*.045/max(1e-4,np.std(x))
  a=np.linspace(0,1,min(160,len(x)//2))
  x[:len(a)]*=a;x[-len(a):]*=a[::-1]
  return x
 x=engine.read_audio
 y=x(w['audio']);a,b=wordrange(y)
 rate=int(rng.integers(76,113))
 key=gain(resample_poly(y[a:b],rate,100))*float(rng.uniform(.7,1.25))
 def carrier(s):
  y=x(s['audio']);a,b=wordrange(y)
  return gain(y[a:b])
 silence=lambda:np.zeros(int(rng.integers(0,1250)),np.float32)
 lead=[silence()];tail=[silence()]
 left=''
 if slot in (1,2):
  lead.extend([carrier(q),silence()])
  left=q['text']
 if slot in (0,2):tail.extend([carrier(r),silence()])
 u=np.concatenate(lead+[key]+tail).astype('float32')
 return u,left
def make(e,g,x):
 solo=set(json.load(open(D/'solo.json')))
 words=[i for i,r in enumerate(g) if r['kind']=='word' and r['ref'] in solo]
 assert len(words)==len(solo)==64
 pool=[i for i,r in enumerate(g) if r['kind'] in ('withword','general') and 1<=r['sec']<=3.1 and len(r['ref'])>=4]
 p=C/'variants.pt'
 if not p.exists():
  rng=random.Random(622)
  plan=[(i,*rng.sample(pool,2),k%3,62000+k*64+j) for k in range(12) for j,i in enumerate(words)]
  saveplan=[dict(word=g[i]['id'],a=g[q]['id'],b=g[r]['id'],slot=k,seed=s) for i,q,r,k,s in plan]
  json.dump(saveplan,open(D/'variants.json','w'))
  blobs=[]
  for j in range(0,len(plan),32):
   xs=[render(g[i],g[q],g[r],k,s) for i,q,r,k,s in plan[j:j+32]]
   ft=encode(e.w,[a for a,t in xs])
   blobs.extend([(b,t) for b,(a,t) in zip(ft,xs)])
  save(blobs,p)
 return words,torch.load(p,weights_only=True,mmap=True),pool
def train2(e,words,examples,pool,g,x,run):
 torch.manual_seed(622)
 model=Bridge().cuda()
 tok=e.w.processor.tokenizer
 enc=lambda s:tok.encode(s,add_special_tokens=False)
 t=e.w.model.thinker
 opt=torch.optim.AdamW(model.parameters(),lr=.0006,fused=True)
 steps=96
 tic=time.time()
 for j in range(steps):
  rng=random.Random(j+61110)
  ids=rng.sample(range(64),16)
  yy=[];xx=[];weights=[]
  for k in ids:
   n=words[k]
   if run=='carrier' and j%4!=0:
    v,prefix=examples[rng.randrange(12)*64+k]
    # Text before the selected word is available only as teacher-forcing context.
    left=enc(prefix);body=enc(g[n]['ref'])
    lab=left+body;weights+=[0.]*len(left)+[1.]*len(body)
   else:
    v=x[n];lab=enc(g[n]['text'])+[151645];weights+=[1.]*len(lab)
   yy.append(lab);xx.append(v)
  # Preserve generic speech by constraining squared change on random non-target frames.
  other=torch.cat([x[i] for i in rng.sample(pool,20)]).cuda()
  with torch.autocast('cuda',dtype=torch.bfloat16):
   logit,labs,z=batch(t,xx,yy,model)
   anchor=model(other)[0]
  per=F.cross_entropy(logit,labs,reduction='none')
  wt=per.new_tensor(weights)
  ce=(per*wt).sum()/wt.sum()
  reg=(z.float().square().mean()*.1+anchor.float().square().mean()*1.5)/.0004
  loss=ce+reg
  opt.zero_grad(set_to_none=True);loss.backward()
  nn.utils.clip_grad_norm_(model.parameters(),1.)
  opt.param_groups[0]['lr']=.001*(.2+.8*(1+math.cos(math.pi*j/steps))/2)
  opt.step()
  if j%24==23:
   print('[EP]',run,j+1,round(float(ce.detach()),4),round(float(reg.detach()),4),round(time.time()-tic,1))
   save(dict(net=model.state_dict(),step=j+1),D/f'{run}{j+1}.pt')
  del logit,loss
if __name__=='__main__':
 from bench import evaluate
 torch.set_num_threads(2)
 e=old();e.w.model.requires_grad_(False)
 g,x=data()
 words,examples,pool=make(e,g,x)
 for run in ['solo','carrier']:
  train2(e,words,examples,pool,g,x,run)
  b=Dialect(e,D/(run+'96.pt')).install()
  evaluate(e,run+'96','dev',b)
  b.remove()
 print('[DONE]')
