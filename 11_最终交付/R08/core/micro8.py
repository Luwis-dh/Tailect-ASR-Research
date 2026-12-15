"""Train a high-rate acoustic detector on the same one-example tasks.
Positive pair and disallowed false negatives are sampled by Mixed (gridB).
No waveform or dictionary metadata are returned from this module.
"""
from ssltape8 import CACHE,cache_guard,path8,active,version,load,save,torch,time,math,np,sha,D,R,PROJ,REV,sys
from unittrain8 import Mixed,G
from gridnet8 import Grid,Filter,nn,F
from fine8 import HZ,N,DIM
import argparse,os
from pathlib import Path
STEPS={'hi':DIM,'bound':DIM+384}
class Small(Grid):
 def __init__(self,mode):
  super().__init__(dim=STEPS[mode],k=12,heads=2,mix=48,width=224,drop=.14)
  self.layers.append(Filter(48,8))
  self.temporal=nn.Sequential(nn.LayerNorm(DIM),nn.Linear(DIM,224),nn.SiLU(),nn.Dropout(.08))
  self.smooth=nn.Conv1d(224,DIM,5,padding=2,groups=7)
  self.mode=mode
 def encode(self,x,m=None,query=False):
  x=x.float()
  a=x[...,:DIM]
  y=self.temporal(a)
  if m is not None:y=y*m[...,None]
  v=a+self.smooth(y.transpose(1,2)).transpose(1,2)
  if self.mode=='bound':v=torch.cat([v,x[...,DIM:]],-1)
  return super().encode(v,m,query)
def fitlookup(index,low,hi):
 return torch.floor((index+.5)*hi/low).long().minimum(hi-1)
def continuous(u,h):
 select=fitlookup(torch.arange(len(u),device=u.device).float(),len(u),torch.as_tensor(len(h),device=u.device))
 return torch.cat([u.float()/23.,h[select].float()],-1)
class Corpus(Mixed):
 def __init__(self,mode):
  super().__init__('hearB');self.mode=mode
  low=self.loc.clone()
  if mode=='hi':
   del self.refs;del self.x;torch.cuda.empty_cache()
  storage={};bounds=[]
  for part,count,hop in [('question',55801,2048),('demo',94331,8192)]:
   spec=version(part)
   vals=[load(path8(part+str(i)),mmap=True) for i in range(0,count,hop)]
   assert all(t['spec']==spec and t['i']==j*hop for j,t in enumerate(vals))
   sizes=sum((t['hn'] for t in vals),[])
   assert len(sizes)==count
   shape=(sum(sizes),DIM) if part=='question' else (count,N,DIM)
   blocks=torch.empty(shape,device='cuda',dtype=torch.int8)
   off=0
   for s in vals:
    t=s['hi'];blocks[off:off+len(t)].copy_(t);off+=len(t)
   assert off==len(blocks)
   storage[part]=blocks
   if part=='question':
    lengths=torch.tensor(sizes,device='cuda')
    hstart=torch.cumsum(lengths,0)-lengths
  self.hx=storage['question'];self.hr=storage['demo']
  # Derive pitch-independent time coordinates from low-rate array offsets only.
  from tapes8 import fitdata
  _,examples=fitdata('hearB')
  n=torch.tensor(list(map(len,examples)),device='cuda')
  starts=torch.cumsum(n,0)-n
  del examples
  ix=torch.searchsorted(starts,low[:,2].contiguous())
  assert torch.equal(starts[ix],low[:,2]) and torch.equal(n[ix],low[:,3]-low[:,2]+1)
  hi=lengths[ix];lo=n[ix];a=hstart[ix]
  mid=fitlookup(low[:,1]-low[:,2],lo,hi)
  self.pts=torch.stack([a,a+hi-1,mid+a],1)
  print('[RATE]',mode,len(self.hx),len(self.hr),torch.cuda.memory_allocated()//1048576)
 def batch(self,seed,n,hard=True):
  ix,skip,words=self.choose(seed,n)
  indices=torch.tensor(ix,device='cuda')
  ref,_,start,end=self.loc[indices].T
  a,b,mid=self.pts[indices].T
  dev=a.device
  # Independent time warp of one demonstration. Extrapolating beyond it replicates an edge.
  j=torch.arange(N,device=dev)[None,:]
  shift=torch.randint(-3,4,(n,1),device=dev)*(torch.rand(n,1,device=dev)<.46)
  rate=(torch.rand(n,1,device=dev)-.5)*.32
  warp=(torch.rand(n,1,device=dev)-.5)*5.
  idx=(j+shift+rate*(j-17.5)+warp*(1-((j-17.5)/17.5).square())).round().long().clamp(0,N-1)
  r=self.hr[ref[:,None],idx].float()/23.
  center=torch.randint(18,65,(n,),device=dev)
  point=mid[:,None]+torch.arange(83,device=dev)[None,:]-center[:,None]
  valid=(point>=a[:,None])&(point<=b[:,None])
  point=point.maximum(a[:,None]).minimum(b[:,None])
  x=self.hx[point].float()/23.
  if self.mode=='bound':
   # Fixed replication without any learned or label-derived correction.
   ix0=(idx.float()*15/(N-1)).round().long()
   r=torch.cat([r,self.refs[ref[:,None],ix0].float()],-1)
   ix1=fitlookup(point-a[:,None],(b-a+1)[:,None],(end-start+1)[:,None])+start[:,None]
   x=torch.cat([x,self.x[ix1].float()],-1)
  # Time masking discourages reliance on any single spike, including a CTC character anchor.
  mask=torch.rand(n,1,device=dev)<.25
  start=torch.randint(N-4,(n,1),device=dev)
  r=r.masked_fill((mask & (j>=start) & (j<start+4))[...,None],0.)
  x=x*valid[...,None]
  return r,x,valid,center,torch.from_numpy(skip).to(dev),words
def episode(net,batch):
 r,x,m,center,skip,words=batch
 b,t=m.size();lab=torch.arange(b,device=m.device)
 k=net.key(r);q=net.search(x,m);z=net.image(q,k)
 avg=z.mean(3).masked_fill(~m[:,None,:,None],-1.)
 align=avg.amax(2).float().mean(-1).masked_fill(skip,-1.)
 rough=F.cross_entropy(align*31.,lab)+F.cross_entropy(align.T*31.,lab)
 with torch.no_grad():
  v=align.clone().fill_diagonal_(-9.)
  hard=v.masked_fill(skip,-9.).topk(11,dim=1).indices
  u=torch.rand_like(v).scatter_(1,hard,-10.).fill_diagonal_(-10.)
  random=u.masked_fill(skip,-10.).topk(5,dim=1).indices
  ix=torch.cat([lab[:,None],hard,random],1)
 n=ix.size(1)
 va=z[lab[:,None],ix].flatten(0,1)
 bg=q[1][:,None,:].expand(b,n,t).reshape(-1,t)
 fg=k[1].mean(1)[ix].flatten();keep=m[:,None,:].expand(b,n,t).reshape(-1,t)
 score=net.decide(va,bg,fg,keep).reshape(b,n,t)
 dist=torch.arange(t,device=m.device)[None,:]-center[:,None]
 main=score[:,0]
 target=(-.5*(dist/4.6).float().square()).masked_fill(~m,-100).softmax(-1)
 timing=F.cross_entropy(main,target)
 pos=main.masked_fill(dist.abs()>8,-30.).amax(-1)
 wrong=score[:,1:].amax(2).masked_fill(skip.gather(1,ix[:,1:]),-30.)
 row=torch.cat([pos[:,None],wrong],1)
 calibrated=F.softplus(-pos).mean()+3*F.softplus(wrong).mean()
 loss=F.cross_entropy(row,torch.zeros_like(lab))+.48*calibrated+.38*timing+.26*rough
 return loss,[loss.detach(),(pos>wrong.max(1).values).float().mean(),((main.argmax(1)-center).abs()<=8).float().mean(),pos.mean().detach(),wrong.max(1).values.mean().detach(),(align.argmax(1)==lab).float().mean()]
def train(opts):
 torch.set_num_threads(2);torch.set_float32_matmul_precision('high')
 torch.cuda.set_per_process_memory_fraction(.432)
 name=opts.name;assert name.isalnum()
 tic=time.monotonic();torch.manual_seed(opts.seed)
 ds=Corpus(opts.mode)
 spec=dict(tape=version('question'),mode=opts.mode,pca=sha(PROJ),layer=STEPS[opts.mode],external=REV,cache=[sha(path8(k)) for k in ('demo','question')],base=sha(D/'hearB.pt'),
           seed=opts.seed,batch=opts.batch,steps=opts.steps,code=sha(Path(__file__)),
           grid=[sha(G/(s+'.py')) for s in ['gridtrain8','gridnet8','dialoggrid8']])
 net=Small(opts.mode).cuda()
 params=list(net.parameters())
 opt=torch.optim.AdamW(params,lr=.001,fused=True,weight_decay=.05)
 f=D/(name+'.resume');start=0
 if f.is_file():
  z=load(f);assert z['spec']==spec;net.load_state_dict(z['net']);opt.load_state_dict(z['opt']);start=z['step'];del z
 print('[BEGIN]',name,start,spec,sum(p.numel() for p in params),torch.cuda.memory_allocated()//1048576)
 acc=[]
 for j in range(start,opts.steps):
  s=opts.seed*1131357+j;torch.manual_seed(s)
  batch=ds.batch(s,opts.batch,True)
  with torch.autocast('cuda',dtype=torch.bfloat16):loss,stats=episode(net,batch)
  opt.zero_grad(set_to_none=True);loss.backward()
  opt.param_groups[0]['lr']=.00125*min(1.,(j+1)/110)*(.06+.94*.5*(1+math.cos(math.pi*j/opts.steps)))
  torch.nn.utils.clip_grad_norm_(params,2.,error_if_nonfinite=True);opt.step()
  acc.append(torch.stack(stats))
  if j==0 or (j+1)%200==0 or j+1==opts.steps:
   vals=[round(v,4) for v in torch.stack(acc).mean(0).tolist()];acc=[]
   print('[FINE]',j+1,vals,round(time.monotonic()-tic,2),'s',torch.cuda.max_memory_allocated()//1048576)
  if (j+1)%500==0 or j+1 in [100,opts.steps//2,opts.steps,opts.pause]:
   u=dict(net=net.state_dict(),spec=spec,step=j+1)
   save(dict(**u,opt=opt.state_dict()),f)
   if j+1 in [500,opts.steps//2,opts.steps,opts.pause]:save(u,D/f'{name}-{j+1}.pt')
   if j+1==opts.steps:save(u,D/(name+'.pt'))
   if j+1==opts.pause:break
 print('[END]',name,j+1,round(time.monotonic()-tic,2))
if __name__=='__main__':
 os.umask(0o077)
 p=argparse.ArgumentParser()
 p.add_argument('name');p.add_argument('mode',choices=list(STEPS))
 for x,n in [('seed',8079),('batch',112),('steps',4000),('pause',-1)]:p.add_argument('--'+x,type=int,default=n)
 train(p.parse_args())

