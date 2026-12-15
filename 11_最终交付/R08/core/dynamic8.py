"""Transfer a recording to different sentences each epoch, including naturally short supports.
Character/spelling supervision is optional and never consumed by sound-only scoring.
"""
from dialogue8 import *
from functools import lru_cache
class Many:
 def __init__(self,base):
  g,x=fitdata(base);a=anchors(base);d=load(out(base),mmap=True);s=load(outpath(base,90000,817),mmap=True)
  assert s['digest']==d['checksum']==digest(D/(base+'.pt'))
  self.tape=torch.cat(x).cuda();self.widths=list(map(len,x));self.off=np.cumsum([0]+self.widths).tolist()
  self.tasks=d['tasks'];self.words=sorted(self.tasks)
  self.full=[w for w in self.words if self.tasks[w][0][1]<0 and len(w)>1];self.single=[w for w in self.words if len(w)==1]
  self.multiple=[w for w in self.words if len(w)>1]
  self.refs=torch.cat([s['refs'],d['values'].flip(0)]).cuda()
  self.pos=a['pos'];self.g=g
  with open(D/'outline8.json') as f:self.lut=json.load(f)
  self.similar=defaultdict(list)
  for w in self.words:
   for p in self._neigh(w):self.similar[p].append(w)
  print('[SAMPLER]',len(self.words),len(self.single),len(self.full),self.tape.shape,self.refs.shape)
 def _neigh(self,w):
  return [w[0],w[-1],'p'+self.lut.get(w[0],w[0]),'p'+self.lut.get(w[-1],w[-1])]
 @lru_cache(maxsize=42000)
 def present(self,i):
  s=self.g[i]['ref']
  return tuple(sorted(set(s[j:j+n] for n in range(1,9) for j in range(len(s)-n+1) if s[j:j+n] in self.tasks)))
 def sample(self,seed,batch=160,complete=.22,hard=.56):
  rng=random.Random(seed);pool={}
  for w in rng.sample(self.full,int(batch*complete)):pool[w]=1
  for w in rng.sample(self.single,int(batch*.065)):pool[w]=1
  for w in rng.sample(self.multiple,batch):
   if len(pool)>=batch:break
   pool.setdefault(w,0)
   if rng.random()<hard and len(pool)<batch:
    p=rng.choice(self._neigh(w));z=rng.choice(self.similar[p]);pool.setdefault(z,0)
  assert len(pool)==batch
  ws=list(pool);idx={w:j for j,w in enumerate(ws)}
  params=[];skip=[]
  for j,(w,prefer) in enumerate(pool.items()):
   tasks=self.tasks[w];item=rng.choice([t for t in tasks if t[1]<0] or tasks) if prefer else rng.choice(tasks)
   r,ref,choices=item;i,k=rng.choice(choices)
   p=self.pos[i];t=(p[k]+p[k+len(w)-1])//2
   params.append((ref,self.off[i]+t,self.off[i],self.off[i+1]-1,p[k+len(w)-1]-p[k]))
   skip.extend((j,idx[s]) for s in self.present(i) if s!=w and s in idx)
  return ws,params,skip
 def batch(self,seed,batch,complete,hard):
  words,params,skip=self.sample(seed,batch,complete,hard)
  rr,center,lo,hi,width=torch.tensor(params,device='cuda').T
  src=self.refs[rr].float()
  shift=(torch.rand(batch,device='cuda')>.55).long()*torch.randint(-2,3,(batch,),device='cuda')
  ix=torch.arange(16,device='cuda')[None,:];speed=.91+.18*torch.rand(batch,1,device='cuda')
  idx=((ix-7.5)*speed+7.5+shift[:,None]).round().long().clamp(0,15)
  src=src[torch.arange(batch,device='cuda')[:,None],idx]
  loc=torch.randint(7,21,(batch,),device='cuda')
  tid=torch.arange(28,device='cuda')[None,:]
  t=center[:,None]+tid-loc[:,None];mask=(t>=lo[:,None])&(t<=hi[:,None])
  h=self.tape[t.clamp(0,len(self.tape)-1)].float()*mask[...,None]
  skipmask=torch.zeros((batch,batch),dtype=torch.bool,device='cuda')
  if skip:
   xx,yy=torch.tensor(skip,device='cuda').T;skipmask[xx,yy]=True
  return src,h,mask,loc,skipmask,words,width
def fit(base,name,seed,n,batch,aux,full,hard,imitate,warm):
 torch.set_num_threads(2);torch.set_float32_matmul_precision('high');torch.manual_seed(seed)
 st=load(D/(base+'.pt'));gr=Many(base)
 scales=(1,2,3,4)
 spec=dict(base=base,checksum=digest(D/(base+'.pt')),seed=seed,n=n,batch=batch,aux=aux,hard=hard,full=full,scales=scales,imitate=imitate,warm=warm)
 net=Pattern(st['chars'],scales=scales).cuda()
 with torch.no_grad():
  net.letters.weight.copy_(F.normalize(st['head']['weight'],dim=-1)*math.sqrt(384));net.letters.weight[0].zero_()
  if warm:
   x=load(D/(warm+'.pt'));assert x['spec']['base']==base
   net.load_state_dict(x['net'])
 params=list(net.parameters());opt=torch.optim.AdamW(params,lr=.001,fused=True,weight_decay=.035)
 path=D/f'{name}.resume';start=0
 if path.is_file():
  f=load(path);assert spec==f['spec'];net.load_state_dict(f['net']);opt.load_state_dict(f['opt']);start=f['step']
 print('[MODEL]',name,spec)
 tic=time.time();acc=[]
 for j in range(start,n):
  s=seed*189511+j;torch.manual_seed(s)
  src,h,m,loc,sk,ws,wd=gr.batch(s,batch,full,hard)
  ids=net.charids(ws,'cuda')
  with torch.autocast('cuda',dtype=torch.bfloat16):
   k,bi=net.key(src);q=net.search(h,m)
   a=net.match(q,k,bi);c=net.text(ids);b=q@c.T
  y=torch.arange(batch,device='cuda')
  loss,stats=objective(a.float(),m,loc,sk)
  if aux:
   ls,stx=objective(b.float(),m,loc,sk,False);loss=loss+aux*ls;stats+=stx[:1]
  if imitate:
   align=k@c.detach().T
   align=align.masked_fill(sk,-1.)
   im=F.cross_entropy(align*21,y)+F.cross_entropy(align.T*21,y)
   soft=F.kl_div((a.amax((1,2)).masked_fill(sk,-1.)*10).log_softmax(-1),
                 (b.detach().amax((1,2)).masked_fill(sk,-1.)*10).softmax(-1),reduction='batchmean')
   loss=loss+(im+.8*soft)*imitate
   stats.append((align.argmax(1)==y).float().mean())
  opt.zero_grad(set_to_none=True);loss.backward()
  opt.param_groups[0]['lr']=(.00055 if warm else .0014)*min(1.,(j+1)/95)*(.09+.91*.5*(1+math.cos(math.pi*j/n)))
  nn.utils.clip_grad_norm_(params,2.,error_if_nonfinite=True);opt.step()
  acc.append(torch.stack([loss]+stats).detach())
  if j%250==0 or j==n-1:
   print('[PROGRESS]',j+1,[round(y,4) for y in torch.stack(acc).mean(0).tolist()],'sec',round(time.time()-tic,2),'peak',torch.cuda.max_memory_allocated()//1048576);acc=[]
  if j+1 in (100,500,n//2,n) or (j+1)%1000==0:
   state=dict(step=j+1,spec=spec,net=net.state_dict());save(dict(**state,opt=opt.state_dict()),path)
   if j+1 in (500,n//2):save(state,D/f'{name}-{j+1}.pt')
   if j+1==n:save(state,D/f'{name}.pt')
if __name__=='__main__':
 p=argparse.ArgumentParser()
 for key,kind,val in [('base',str,'hearB'),('seed',int,854),('steps',int,6200),('batch',int,160),('aux',float,.55),('full',float,.22),('hard',float,.58),('imitate',float,.30),('warm',str,'')]:p.add_argument('--'+key,type=kind,default=val)
 p.add_argument('name');a=p.parse_args()
 fit(a.base,a.name,a.seed,a.steps,a.batch,a.aux,a.full,a.hard,a.imitate,a.warm)
