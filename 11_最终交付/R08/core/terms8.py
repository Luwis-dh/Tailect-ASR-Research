"""One support -> full time search. No orthographic, character or token input. Train on other words."""
import torch
from torch import nn
from torch.nn import functional as F
class Track(nn.Module):
 def __init__(self,dim=384,hid=192,out=192,mode='base',width=3):
  super().__init__();self.mode=mode;self.width=width;self.out=out
  self.pre=nn.Sequential(nn.LayerNorm(dim),nn.Linear(dim,hid),nn.LayerNorm(hid),nn.SiLU(),nn.Dropout(.12))
  self.stem=nn.Sequential(nn.Linear(hid*3,384),nn.LayerNorm(384),nn.GELU(),nn.Dropout(.12),nn.Linear(384,out))
  self.res=nn.Linear(dim,out,bias=False)
  if mode=='asym':
   self.read=nn.Sequential(nn.Linear(hid*3,384),nn.LayerNorm(384),nn.GELU(),nn.Dropout(.12),nn.Linear(384,out))
   self.skip=nn.Linear(dim,out,bias=False)
 def combine(self,u,v,ref=False):
  y=(self.read(u)+self.skip(v)) if self.mode=='asym' and ref else (self.stem(u)+self.res(v))
  return F.normalize(y.float(),dim=-1)
 def key(self,x):
  z=self.pre(x).unflatten(1,(3,-1))
  return self.combine(z.mean(2).flatten(1),x.mean(1),True)
 def search(self,x):
  # Local pooling with ordered thirds. Deliberately use zeros at edges for both training and deployment.
  a=self.pre(x)
  def pool(v,k):return F.avg_pool1d(v.transpose(1,2),k,1,k//2).transpose(1,2)
  w=self.width
  y=pool(a,w)
  k=1 if w==1 else w-1
  u=torch.cat([F.pad(y,(0,0,k,0))[:,:y.size(1)],y,F.pad(y,(0,0,0,k))[:,k:]],-1)
  return self.combine(u,pool(x,2*k+w))
def resample(h,n=12):
 return h[torch.linspace(0,len(h)-1,n,device=h.device).round().long()]
def windowed(z,m):
 return z.masked_fill(~m,-1.)

