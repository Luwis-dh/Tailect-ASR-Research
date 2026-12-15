"""Example matching, multi-rate sequence comparison and a separate spelling control."""
import torch
from torch import nn
from torch.nn import functional as F
class Pattern(nn.Module):
 def __init__(self,chars,dim=384,mid=160,out=192,scales=(1,2,3),drop=.12):
  super().__init__()
  self.scales=scales
  self.front=nn.Sequential(nn.LayerNorm(dim),nn.Linear(dim,mid),nn.LayerNorm(mid),nn.GELU(),nn.Dropout(drop))
  self.smooth=nn.Sequential(nn.Linear(mid,2*mid),nn.GLU(),nn.Dropout(.08))
  def body(n):return nn.Sequential(nn.LayerNorm(n),nn.Linear(n,384),nn.SiLU(),nn.Dropout(drop),nn.Linear(384,out))
  self.sup=body(mid*5);self.read=body(mid*5)
  self.mean=nn.Linear(mid,out,bias=False)
  self.letters=nn.Embedding(len(chars),dim,padding_idx=0)
  self.charhead=body(mid*5);self.char={c:i for i,c in enumerate(chars)}
  self.noise=nn.Sequential(nn.LayerNorm(mid),nn.Linear(mid,1))
  nn.init.zeros_(self.noise[-1].weight);nn.init.zeros_(self.noise[-1].bias)
 def key(self,x):
  h=self.front(x)
  # Ignore interpolation length as a cue. All supports reduce to 5 independent temporal bins.
  v=F.adaptive_avg_pool1d(h.transpose(1,2),5).transpose(1,2)
  u=v.mean(1)
  k=self.sup(v.flatten(1))+self.mean(u)
  return F.normalize(k.float(),dim=-1),self.noise(u).float().squeeze(-1).tanh()*.06
 def text(self,ids):
  v=self.letters(ids).float()
  h=self.front(v)
  return F.normalize((self.charhead(h.flatten(1))+self.mean(h.mean(1))).float(),dim=-1)
 def charids(self,words,device):
  def ids(w):
   return [self.char.get(w[round(i*(len(w)-1)/4)],0) for i in range(5)]
  return torch.tensor([ids(w) for w in words],device=device)
 def search(self,x,mask):
  q=self.front(x);m=mask[...,None].to(q.dtype)
  q=q*m
  a=(q+self.smooth(F.avg_pool1d(q.transpose(1,2),3,1,1).transpose(1,2)))*m
  windows=[]
  for s in self.scales:
   v=F.avg_pool1d(a.transpose(1,2),3,1,1).transpose(1,2) if s>=2 else a
   p=F.pad(v,(0,0,s*2,s*2))
   windows.append(torch.cat([p[:,i:i+x.size(1)] for i in range(0,4*s+1,s)],dim=-1))
  z=torch.stack(windows,dim=2)
  return F.normalize((self.read(z)+self.mean(z.unflatten(-1,(5,-1)).mean(-2))).float(),dim=-1)
 def match(self,q,key,bias):
  return q@key.T+bias
def scores(net,h,mask,keys,bias):
 q=net.search(h,mask);d=net.match(q,keys,bias)
 s,scale=d.max(2);s=s.masked_fill(~mask[...,None],-1.)
 a,t=s.max(1)
 return a,t,scale.gather(1,t[:,None,:]).squeeze(1),s

