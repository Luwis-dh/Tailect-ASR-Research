"""Meta-train a detector on independently cropped references with known true negatives."""
from cropset8 import *
from patch8 import Pattern
class Groups:
 def __init__(self,name,n=90000,seed=817):
  g,x=fitdata(name);a=anchors(name);self.tape=torch.cat(x).cuda();off=np.cumsum([0]+list(map(len,x)))
  d=load(outpath(name,n,seed),mmap=True)
  assert d['digest']==digest(D/(name+'.pt'))
  self.refs=d['refs'].cuda();self.items=[];self.words=[];self.index=defaultdict(list);self.neighbors=defaultdict(list)
  self.ids=[];self.occ=defaultdict(list)
  self.primary={};self.ext=[]
  for j,(i,r,k,t,w,aug) in enumerate(d['plan']):
   assert g[i]['ref'][r:r+len(w)]==w==g[k]['ref'][t:t+len(w)] and g[i]['group']!=g[k]['group'] and g[i]['ref']!=g[k]['ref']
   self.index[w].append(j)
   q=a['pos'][k]
   code=(off[k]+(q[t]+q[t+len(w)-1])//2,off[k],off[k+1]-1)
   self.items.append(code);self.words.append(w)
   self.ids.append((k,t));self.occ[w].append((i,k,g[i]['group']))
  for i,r in enumerate(g):
   if r['kind']!='word':continue
   w=r['ref']
   if w not in self.index:continue
   b,e=a['times'][i]
   self.primary[w]=len(self.ext);self.ext.append(resample(x[i][b:e],16))
  self.lex=sorted(self.index)
  if self.ext:self.refs=torch.cat([self.refs,torch.stack(self.ext).cuda()])
  for w in self.lex:
   for c in set(w[0]+w[-1]):self.neighbors[c].append(w)
  self.all=list(range(len(self.items)));self.loc=torch.tensor(np.array(self.items),device='cuda')
  self.tutor=sorted(self.primary)
  # Nearby labels in the query prevent accidental positives becoming train negatives.
  self.accidental=[]
  vocab=set(self.lex)
  for w,(i,t) in zip(self.words,self.ids):
   text=g[i]['ref'][max(0,t-5):t+len(w)+5]
   self.accidental.append({text[b:b+n] for n in (2,3,4,5) for b in range(len(text)+1-n) if text[b:b+n] in vocab and text[b:b+n]!=w})
  print('[PLAN]',len(self.lex),'single support tasks',len(self.items),'real',len(self.tutor),'clip tensor',self.refs.shape,'query tape',self.tape.shape)
 def choose(self,seed,batch,hard=True):
  rng=random.Random(seed);out={}
  for w in rng.sample(self.tutor,min(len(self.tutor),batch//24)):out[w]=1
  for w in rng.sample(self.lex,batch):
   if len(out)>=batch:break
   out.setdefault(w,0)
   if hard and len(out)<batch and rng.random()<.5:
    d=self.neighbors[rng.choice([w[0],w[-1]])];u=rng.choice(d)
    out.setdefault(u,0)
  words=list(out);ix=[rng.choice(self.index[w]) for w in words]
  refid=[self.primary[w]+len(self.items) if out[w] else j for w,j in zip(words,ix)]
  lut={w:k for k,w in enumerate(words)}
  skip=[(i,lut[t]) for i,j in enumerate(ix) for t in self.accidental[j] if t in lut]
  return words,ix,refid,skip
 def batch(self,seed,batch=160,hard=True):
  words,ix,refid,skip=self.choose(seed,batch,hard)
  ri=torch.tensor(refid,device='cuda')
  src=self.refs[ri].float()
  shift=(torch.rand(batch,device='cuda')>.55).long()*torch.randint(-1,2,(batch,),device='cuda')
  idx=(torch.arange(16,device='cuda')[None,:]+shift[:,None]).clamp(0,15)
  src=src[torch.arange(batch,device='cuda')[:,None],idx]
  center,lo,hi=self.loc[torch.tensor(ix,device='cuda')].T
  loc=torch.randint(6,17,(batch,),device='cuda')
  tid=torch.arange(23,device='cuda')[None,:]
  t=center[:,None]+tid-loc[:,None];mask=(t>=lo[:,None])&(t<=hi[:,None])
  h=self.tape[t.clamp(0,len(self.tape)-1)].float()*mask[...,None]
  skipmask=torch.zeros((batch,batch),dtype=torch.bool,device='cuda')
  if skip:
   xx,yy=torch.tensor(skip,device='cuda').T;skipmask[xx,yy]=True
  return src,h,mask,loc,skipmask,words
def objective(dots,mask,loc,skipmask,needtime=True):
 label=torch.arange(len(loc),device=dots.device)
 times=torch.arange(dots.size(1),device=dots.device)[None,:]
 good=mask&((times-loc[:,None]).abs()<=2)
 v=dots.amax(2).masked_fill(~mask[:,:,None],-1.)
 pred=v.amax(1).masked_fill(skipmask,-1.)
 local=v[label,:,label]
 pos=local.masked_fill(~good,-1.).amax(1)
 diag=label[:,None]==label[None,:]
 full=torch.where(diag,pos[:,None],pred)
 neg=full.masked_fill(diag,-1.)
 pair=F.cross_entropy(full*27,label)+F.cross_entropy(full.T*27,label)
 # Logistic pair loss uses both extreme confusers and more typical negatives.
 worst=neg.topk(4,dim=0).values
 reject=F.softplus((.42-pos)*30).mean()+F.softplus((worst-.375)*30).mean()+F.softplus((neg-.28)*25).mean()
 timing=0.;predloc=(local.argmax(1)-loc).abs()<=2
 if needtime:
  target=(-.5*(times-loc[:,None]).float().square()).masked_fill(~mask,-1e4).softmax(-1)
  timing=F.cross_entropy(local*15,target)
 return pair+.55*reject+.25*timing,[(full.argmax(1)==label).float().mean(),predloc.float().mean(),pos.mean(),worst[0].mean()]
def fit(base,name,seed=830,n=5200,batch=144,aux=.5,hard=True,scales=(1,2,3)):
 torch.set_num_threads(2);torch.set_float32_matmul_precision('high');torch.manual_seed(seed)
 gr=Groups(base);st=load(D/(base+'.pt'))
 spec=dict(base=base,checksum=digest(D/(base+'.pt')),seed=seed,n=n,batch=batch,aux=aux,hard=hard,scales=scales)
 model=Pattern(st['chars'],scales=scales).cuda()
 with torch.no_grad():
  model.letters.weight.copy_(F.normalize(st['head']['weight'],dim=-1)*math.sqrt(384));model.letters.weight[0].zero_()
 params=list(model.parameters());opt=torch.optim.AdamW(params,lr=.0013,fused=True,weight_decay=.04)
 start=0;path=D/f'{name}.resume'
 if path.is_file():
  f=load(path);assert spec==f['spec'];model.load_state_dict(f['net']);opt.load_state_dict(f['opt']);start=f['step']
 tic=time.time()
 print('[START]',name,spec,'trainable',sum(p.numel() for p in params if p.requires_grad))
 accum=[]
 for j in range(start,n):
  s=seed*1131357+j;torch.manual_seed(s)
  ref,x,m,loc,skip,ws=gr.batch(s,batch,hard)
  chars=model.charids(ws,'cuda')
  with torch.autocast('cuda',dtype=torch.bfloat16):
   k,bi=model.key(ref);q=model.search(x,m)
   a=model.match(q,k,bi)
   if aux:
    p=model.text(chars)
    b=q@p.T
  loss,stats=objective(a.float(),m,loc,skip)
  if aux:
   lb,sb=objective(b.float(),m,loc,skip,False)
   loss=loss+aux*lb;stats+=sb[:1]
  opt.zero_grad(set_to_none=True);loss.backward()
  opt.param_groups[0]['lr']=.00135*min(1,(j+1)/105)*(.07+.93*.5*(1+math.cos(math.pi*j/n)))
  nn.utils.clip_grad_norm_(params,2.,error_if_nonfinite=True);opt.step()
  accum.append(torch.stack([loss]+stats).detach())
  if j%200==0 or j==n-1:
   print('[PROGRESS]',j+1,[round(y,4) for y in torch.stack(accum).mean(0).tolist()],'sec',round(time.time()-tic,2),'peak',torch.cuda.max_memory_allocated()//1048576)
   accum=[]
  if j+1 in (100,500,n//2,n) or (j+1)%1000==0:
   state=dict(step=j+1,spec=spec,net=model.state_dict())
   save(dict(**state,opt=opt.state_dict()),path)
   if j+1 in (500,n//2,n):save(state,D/f'{name}-{j+1}.pt')
   if j+1==n:save(state,D/f'{name}.pt')
def loadmeta(name,device='cuda'):
 z=load(D/(name+'.pt'));base=z['spec']['base'];st=load(D/(base+'.pt'));assert digest(D/(base+'.pt'))==z['spec']['checksum']
 model=Pattern(st['chars'],scales=z['spec']['scales']);model.load_state_dict(z['net'])
 return base,model.eval().to(device)
if __name__=='__main__':
 p=argparse.ArgumentParser()
 p.add_argument('base');p.add_argument('name');p.add_argument('--seed',type=int,default=830);p.add_argument('--steps',type=int,default=5200);p.add_argument('--batch',type=int,default=144);p.add_argument('--aux',type=float,default=.5);p.add_argument('--simple',action='store_true');p.add_argument('--single',action='store_true')
 a=p.parse_args();fit(a.base,a.name,a.seed,a.steps,a.batch,a.aux,not a.simple,(2,) if a.single else (1,2,3))

