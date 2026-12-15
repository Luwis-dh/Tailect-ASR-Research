"""Learn to tell a genuine sound match from a coincidental one.
The detector receives only a support tensor and a query tensor, no spelling or per-word identities.
The CTC head is a learned projection. Only overlap/entropy is used, never token IDs as features.
"""
from evidence8 import Index,GridScorer,G,Encoder,D,R,sha,VOICE
import torch,math,numpy as np
from torch.nn import functional as F
CG=R/'rival/gridc'
def descriptor(x,head):
 # CTC evidence during training and test consists of distributions on a shared latent alphabet.
 v=F.linear(x.float(),*head)
 p=v.softmax(-1);speech=(1.-p[...,0])
 top,cat=v[...,1:].topk(3,-1)
 scale=(top/1.65).softmax(-1)
 conf=(top[...,0]-top[...,1]).clamp(max=15.)
 return F.normalize(x.float(),dim=-1),speech,cat,scale,conf
def motion(rep):
 x,sp,cat,scale,conf=rep
 adj=(x[:,1:]*x[:,:-1]).sum(-1)
 change=adj<.99995
 width=change.float().sum(-1)+1
 return [width,adj.amin(-1),adj.mean(-1),sp.amax(-1),sp.mean(-1),
         (sp>.5).float().sum(-1)/16.*width,conf.mean(-1),conf.amax(-1),
         (cat[:,1:,0]!=cat[:,:-1,0]).float().sum(-1)]
def draw(x,at):
 # [B,T,W] using one location for every utterance and every competing sound.
 return x.gather(1,at[:,None,:]).squeeze(1)
def aggregate(v,m,loc):
 n,t,w=v.size();mask=m[...,None]
 around=torch.arange(t,device=v.device)[None,:,None]-loc[:,None,:]
 mx,when=v.max(1)
 core=draw(v,loc)
 near=v.masked_fill(around.abs()>2,-30.).amax(1)
 remote=v.masked_fill(around.abs()<=5,-30.).amax(1)
 remote=torch.where(remote< -25.,mx,remote)
 mu=(v.masked_fill(~mask,0.).sum(1)/m.sum(1,keepdim=True))
 d=torch.abs(when-loc).float()
 peak=(v>=(mx[:,None,:]-.45)).logical_and(mask).sum(1).float()
 return [mx,core,near,mx-remote,mu,mx-mu,d.clamp_max(18.),peak]
def related(query,key,m,where):
 # Compare a 19-frame interval against the entire 16-bin example, in time order.
 q,act,cat,weight,conf=query
 r,bt,rcat,wb,cf=key
 B,T,D=q.size();W=len(r)
 steps=torch.arange(-9,10,device=m.device)
 times=where[:,:,None]+steps
 ok=(times>=0)&(times<m.sum(1)[:,None,None])
 times=times.clamp(0,T-1)
 batch=torch.arange(B,device=m.device)[:,None,None]
 v=q[batch,times]
 raw=torch.matmul(v,r.transpose(1,2))
 activity=act[batch,times].masked_fill(~ok,0.)
 people=cat[batch,times];score=weight[batch,times]
 match=raw.new_zeros(raw.shape)
 for j in range(3):
  for k in range(3):
   check=people[:,:,:,j,None]==rcat[None,:,None,:,k]
   prod=score[:,:,:,j,None]*wb[None,:,None,:,k]
   match+=check*prod
 sal=match*(.10+.90*activity[:,:,:,None])*(.10+.90*bt[None,:,None,:])
 vals=[]
 for a in [raw,match,sal]:
  matrix=a.masked_fill(~ok[...,None],-1.)
  best,pos=matrix.max(2)
  center=matrix[:,:,4:-4].amax(2)
  expected=(best*bt[None]).sum(2)/bt.sum(1)[None].clamp_min(.015)
  vals.extend([best.amax(2),best.amin(2),best.mean(2),center.mean(2),expected,
   (pos[:,:,3:]-pos[:,:,:-3]).float().mean(2),
   (pos[:,:,3:]<pos[:,:,:-3]).float().mean(2)])
  # Monotone, variable length diagonals. A small local tolerance admits durations and reductions.
  smooth=F.max_pool1d(matrix.flatten(0,1).transpose(1,2),3,1,1).reshape(B,W,16,19)
  lens=torch.tensor([2.,4.,6.,8.,10.,12.,15.],device=m.device)
  u=(torch.linspace(-.5,.5,16,device=m.device)[:,None]*lens[None]+9).round().long()
  local=smooth.gather(-1,u[None,None].expand(B,W,-1,-1)).mean(2)
  vals.extend([local.amax(2),local.argmax(2).float()])
 return vals
class Sensors:
 def __init__(self,obj=None,extra=True,unit=''):
  self.i=obj or Index(Encoder(False),grids=['gridA','gridB'])
  self.c=GridScorer(CG/'gridC.pt',device='cuda',hear_sha=sha(D/'hearB.pt')) if extra else None
  self.unit=unit
  if unit:
   from audgrid8 import unitload
   self.net,self.mode=unitload(unit)
  self.head=self.i.encoder.head
 @torch.inference_mode()
 def register(self,refs,units=None,install=True):
  x=refs.float().cuda()
  if install:self.i.install(x,None)
  if self.c:self.c.register(x)
  if self.unit:
   self.ku=self.net.key(self.transform(units,x))
  self.key=descriptor(x,self.head)
  self.static=motion(self.key)
 def transform(self,units,x):
  from audgrid8 import inputs
  a=units.cuda().float()
  return inputs(torch.cat([a,x],-1) if self.mode=='joined' else a,self.mode)
 @torch.inference_mode()
 def batch(self,h,m,unit=None,d=None):
  h=h.float();d=d if d is not None else self.i.batch(h,m)
  gA,gB,p,a=[d[k] for k in ('gridA','gridB','an','a')]
  streams=[gA,gB,p,a]
  focus=.4*gA+.6*gB+2.2*(p-1.)
  if self.c:
   c=self.c(h,m);streams.append(c)
   focus+=.44*c
  if self.unit:
   q=self.net.search(self.transform(unit,h),m)
   cap=max(1,26000//(h.shape[0]*h.shape[1]))
   z=torch.cat([self.net.score(q,[v[t:t+cap] for v in self.ku],m) for t in range(0,len(self.ku[0]),cap)],dim=1).transpose(1,2)
   streams.append(z);focus+=.36*z
  raw=focus.amax(1);loc=focus.argmax(1)
  dur=m.sum(1,keepdim=True).float()
  stats=[dur.expand_as(raw),raw,loc/dur,(dur-loc).clamp(max=12.),loc.float().clamp(max=12.)]
  for v in streams:stats+=aggregate(v,m,loc)
  stats.extend(t[None].expand_as(raw) for t in self.static)
  stats.extend(related(descriptor(h,self.head),self.key,m,loc))
  data=torch.stack(stats,-1).float()
  return data,raw,loc

