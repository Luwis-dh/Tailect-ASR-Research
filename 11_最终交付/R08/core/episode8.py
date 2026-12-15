"""R08 episodic sound matching. Distinct support and query; strongly prefer disjoint speaker components."""
from tapes8 import *
from terms8 import Track,resample
class Episodes:
 def __init__(self,name,training=True,external=None,strict=False):
  g,x=fitdata(name);a=anchors(name)
  self.g=g;off=np.cumsum([0]+list(map(len,x))).tolist()
  self.tape=torch.cat(x).cuda()
  self.all={};self.orig={};self.cross=set();self.hard=defaultdict(list)
  self.pos=a['pos'];self.scripts=[]
  for i,r in enumerate(g):
   if r['kind']=='word':
    aa,bb=a['times'][i]
    self.orig[r['ref']]=(i,off[i]+aa,off[i]+bb-1,off[i],off[i+1]-1)
   self.scripts.append(r['ref'])
  self.off=off
  for word,nodes in a['pairs'].items():
   if len(word) not in (2,3,4,5):continue
   label=[]
   for i,j in nodes:
    p=self.pos[i];z=j+len(word)-1;u=p[j];v=p[z];lo=off[i];hi=off[i+1]-1
    if v-u>17:continue
    left=max(0,u-2,(u+p[j-1]+1)//2 if j else 0)
    right=min(hi-lo,v+2,(v+p[z+1])//2 if z+1<len(p) else v+2)
    if left>=right:continue
    label.append((i,lo+left,lo+right,lo,hi))
   if len({g[e[0]]['ref'] for e in label})<2:continue
   d=[e for e in label if g[e[0]]['group']]
   if len({g[e[0]]['group'] for e in d})>=2:self.cross.add(word)
   elif strict:continue
   self.all[word]=label
   for unit in set(word):self.hard[unit].append(word)
  self.words=sorted(self.all);self.real=sorted(set(self.orig)&set(self.all))
  self.cross=sorted(self.cross)
  self.group=[v['group'] for v in g];self.extra=external
  print('[TRAIN PAIRS]',len(self.words),'terms;',len(self.real),'isolated;',len(self.cross),'cross-group','frames',len(self.tape))
 def pick(self,rng,k,labels=None):
  z=self.all[k] if labels is None else labels
  r=rng.choice(z);d=None
  for trial in range(16):
   c=rng.choice(z)
   if self.scripts[r[0]]==self.scripts[c[0]]:continue
   d=c
   if self.group[r[0]] and self.group[c[0]] and self.group[r[0]]!=self.group[c[0]]:break
   if trial>5:break
  if d is None:d=next(c for c in z if self.scripts[r[0]]!=self.scripts[c[0]])
  return r,d
 def draw(self,seed,batch=192,hard=True):
  rng=random.Random(seed)
  keys={k:1 for k in rng.sample(self.real,min(batch//13,len(self.real)))}
  for k in rng.sample(self.cross,batch//3):
   if k not in keys:keys[k]=0
   if hard:
    r=rng.choice(self.hard[rng.choice(k)])
    if r not in keys:keys[r]=0
  for k in rng.sample(self.words,batch):
   if len(keys)>=batch:break
   if k not in keys:keys[k]=0
  u=[];v=[];labels=[]
  for w,use in keys.items():
   s,q=self.pick(rng,w)
   if use:s=self.orig[w]
   u.append(s);v.append(q);labels.append(w)
  return u,v,labels
 def tensors(self,u,v,radius=10,shift=4):
  a,b,lo,hi=torch.tensor([row[1:] for row in u],device='cuda').T
  jitter=torch.randint(-1,2,(2,len(a)),device='cuda')
  begin=torch.maximum(lo,a+jitter[0]);end=torch.maximum(begin,torch.minimum(hi,b+jitter[1]))
  tid=torch.linspace(0,1,12,device='cuda')
  ids=(begin[:,None]+(end-begin)[:,None]*tid).round().long()
  ids=torch.minimum(hi[:,None],ids)
  ref=self.tape[ids].float()
  a,b,lo,hi=torch.tensor([row[1:] for row in v],device='cuda').T
  positions=(a+b)//2
  loc=radius+torch.randint(-shift,shift+1,(len(a),),device='cuda')
  t=torch.arange(2*radius+1,device='cuda')[None,:]
  ids=positions[:,None]+t-loc[:,None];mask=(ids>=lo[:,None])&(ids<=hi[:,None])
  ctx=self.tape[ids.clamp(0,len(self.tape)-1)].float()*mask[...,None]
  return ref,ctx,mask,loc
def train(base,name,n,mode,bs,seed,kind='dense',width=3):
 torch.set_num_threads(2);torch.manual_seed(seed);torch.set_float32_matmul_precision('high')
 epi=Episodes(base)
 params=dict(dim=epi.tape.size(1),mode=mode,width=width);model=Track(**params).cuda()
 opt=torch.optim.AdamW(model.parameters(),lr=.001,fused=True,weight_decay=.05)
 start=0;spec=dict(base=base,base_digest=digest(D/(base+'.pt')),params=params,seed=seed,steps=n,kind=kind,bs=bs)
 p=D/f'{name}.resume'
 if p.is_file():
  ck=load(p);assert spec==ck['spec'];model.load_state_dict(ck['net']);opt.load_state_dict(ck['opt']);start=ck['step']
 print('[START]',name,spec,'trainable',sum(p.numel() for p in model.parameters()))
 tic=time.time();label=torch.arange(bs,device='cuda')
 for j in range(start,n):
  wseed=seed*777253+j;torch.manual_seed(wseed)
  u,v,labels=epi.draw(wseed,bs,kind!='simple')
  ref,ctx,mask,loc=epi.tensors(u,v)
  rng=torch.arange(ctx.size(1),device='cuda')[None,:]
  with torch.autocast('cuda',dtype=torch.bfloat16):
   keys=model.key(ref)
   query=model.search(ctx)
   dots=(query@keys.T).float()
  good=mask&((rng-loc[:,None]).abs()<=2)
  scores=dots.masked_fill(~mask[...,None],-1.).amax(1)
  near=dots.masked_fill(~good[...,None],-1.).amax(1)
  pos=near.diagonal()
  block=(label[:,None]==label[None,:])
  pred=torch.where(block,near,scores)
  loss=F.cross_entropy(pred*25,label)+F.cross_entropy(pred.T*25,label)
  if kind!='simple':
   hard=scores.masked_fill(block,-1.)
   # Train a rejection boundary as well as within-batch ordering.
   negative=(hard.topk(5,dim=0).values-.42)*26
   loss=loss+.35*(F.softplus((.45-pos)*26).mean()+F.softplus(negative).mean())
   target=(-(rng-loc[:,None]).float().square()*.42).masked_fill(~mask,-1000.).softmax(-1)
   local=dots[label,:,label].masked_fill(~mask,-1.)
   loss=loss+.36*F.cross_entropy(local*13,target)
  opt.zero_grad(set_to_none=True);loss.backward()
  opt.param_groups[0]['lr']=.0015*min(1,(j+1)/90)*(.09+.91*.5*(1+math.cos(math.pi*j/n)))
  nn.utils.clip_grad_norm_(model.parameters(),2.,error_if_nonfinite=True);opt.step()
  if j%250==0 or j==n-1:
   print('[PROGRESS]',j+1,'loss %.4f'%float(loss.detach()),'positive %.4f'%float(pos.detach().mean()),'train %.4f'%float((pred.detach().argmax(1)==label).float().mean()),'sec',round(time.time()-tic,2),'peak',torch.cuda.max_memory_allocated()//1048576)
  if j+1 in (100,500,1000,n//2,n) or (j+1)%1000==0:
   state=dict(net=model.state_dict(),spec=spec,step=j+1)
   save(dict(**state,opt=opt.state_dict()),p)
   if j+1 in (500,n//2,n):save(state,D/f'{name}-{j+1}.pt')
   if j+1==n:save(state,D/f'{name}.pt')
def tracker(name):
 ck=load(D/(name+'.pt'));spec=ck['spec']
 assert spec['base_digest']==digest(D/(spec['base']+'.pt'))
 model=Track(**spec['params']);model.load_state_dict(ck['net'])
 return spec['base'],model.eval().cuda()
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('base');p.add_argument('name');p.add_argument('--steps',type=int,default=2700)
 p.add_argument('--mode',default='base');p.add_argument('--bs',type=int,default=192);p.add_argument('--seed',type=int,default=824)
 p.add_argument('--kind',default='dense');p.add_argument('--width',type=int,default=3)
 a=p.parse_args();train(a.base,a.name,a.steps,a.mode,a.bs,a.seed,a.kind,a.width)

