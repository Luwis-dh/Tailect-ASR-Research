"""Explicit soft monotone alignment as an inductive bias in a word-independent episode.
Eight support steps advance in order. Each transition can repeat, advance one frame
or jump across a local change. The query does not need to end at the edge of a file.
Two rates share the same feature extraction. One control reverses only the path calculation.
"""
from pathlib import Path
import sys,torch
from torch import nn
from torch.nn import functional as F
G=Path(__file__).resolve().parents[1]/'rival/grid8'
if str(G) not in sys.path:sys.path.insert(0,str(G))
from gridnet8 import Grid
def progress(x,m,cost):
 # x is batch, query time, channels, number of supports.
 # Posterior-weighted expectation over predecessor paths; no clipping to a single speed.
 y=x.permute(3,0,1,2).contiguous()
 mask=m[...,None]
 y=y.masked_fill(~mask[None],-30.)
 prev=y[0]
 projected=[prev];t=x.size(1)
 for i in range(1,x.shape[-1]):
  q=F.pad(prev,(0,0,3,0),value=-60.).unfold(1,4,1).flip(-1)
  z=q-cost
  a=(z*1.55).softmax(-1)
  prev=(a*z).sum(-1)+y[i]
  projected.append(prev/(i+1))
 return torch.stack(projected,dim=-1)
def paths(x,m,cost):
 a=progress(x[...,:5],m,cost)
 b=progress(x[...,3:].flip((1,3)),m.flip(1),cost).flip(1)
 return torch.cat([a,b],-1)
class Order(Grid):
 def __init__(self,dim=1024):
  super().__init__(dim=dim)
  self.mixer=nn.Sequential(nn.Linear(8*2+2+10*3,48),nn.SiLU())
  self.val=nn.Parameter(torch.tensor([[.0,.42,1.15,2.4],[.26,.0,.25,.98],[.86,.31,.0,.45]]))
  self.control='normal'
 def decide(self,a,bg,fg,keep):
  raw=a.flatten(2).float()*7.5
  evidence=a.float().mean(2,keepdim=True).expand(-1,-1,3,-1)*7.5
  cost=self.val.clamp(0.,3.)
  feat=paths(evidence,keep,cost)
  if self.control=='reverse':feat=paths(evidence.flip(-1),keep,cost)
  elif self.control=='scramble':
   ix=torch.tensor([0,2,4,6,1,3,5,7],device=a.device)
   feat=paths(evidence.index_select(-1,ix),keep,cost)
  else:assert self.control=='normal'
  x=torch.cat([raw,bg.unsqueeze(-1),fg[:,None,None].expand(-1,a.size(1),1),feat.flatten(2)],-1)
  h=self.mixer(x);m=keep[...,None].to(h.dtype);h=h*m
  for op in self.layers:h=op(h,m)
  s=self.out(h).squeeze(-1).float()
  return (s*2.5).masked_fill(~keep,-30.)
def unit():
 torch.set_num_threads(2);torch.manual_seed(8359)
 grid=Order();b=21
 m=torch.ones((b,27),dtype=torch.bool);m[0,14:]=False;m[1,:9]=False
 x=torch.randn((b,27,1024));r=torch.randn((b,16,1024))
 from gridtrain8 import episode
 loss,v=episode(grid,(r,x,m,torch.full([b],11),torch.zeros(b,b,dtype=torch.bool),[]))
 loss.backward()
 assert grid.val.grad is not None and torch.isfinite(grid.val.grad).all() and grid.val.grad.abs().sum()>0
 grid.eval()
 with torch.no_grad():
  u=grid.score(grid.search(x,m),grid.key(r),m)
  assert u.shape==(b,b,27) and (u[0,:,14:]==-30).all() and torch.isfinite(u).all()
  for action in ['reverse','scramble']:
   grid.control=action
   v=grid.score(grid.search(x,m),grid.key(r),m);assert (u-v).abs().max()>.01
 print('[ORDERED-SIMULATE]',list(u.shape),float(loss.detach()),float(grid.val.grad.abs().sum()))
if __name__=='__main__':unit()
