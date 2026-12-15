"""Independent R08 acoustic learner modules. No vocabulary lookup in the acoustic matcher."""
import torch,math
from torch import nn
from torch.nn import functional as F
class Conv(nn.Module):
 def __init__(self,d,w=3,p=.12):
  super().__init__()
  self.norm=nn.LayerNorm(d);self.l=nn.Linear(d,d*2)
  self.conv=nn.Conv1d(d,d,w,padding=w//2,groups=d)
  self.s=nn.Sequential(nn.LayerNorm(d),nn.SiLU(),nn.Linear(d,d),nn.Dropout(p))
 def forward(self,x,m):
  y=F.glu(self.l(self.norm(x)),dim=-1)*m
  z=self.conv(y.transpose(1,2)).transpose(1,2)
  return (x+self.s(z))*m
class Speech(nn.Module):
 def __init__(self,d=384,taps=1):
  super().__init__()
  self.d=d;self.taps=taps
  self.lin=nn.Linear(6144,d)
  self.ff=nn.Sequential(nn.LayerNorm(d),nn.GELU(),nn.Dropout(.14),nn.Linear(d,d),nn.Dropout(.08))
  self.convs=nn.ModuleList([Conv(d,3 if i==0 else 5) for i in range(taps)])
  self.ln=nn.LayerNorm(d)
 def forward(self,x,mask):
  u=self.lin(x);v=u+self.ff(u)
  m=mask[...,None].to(v.dtype)
  for block in self.convs:v=block(v,m)
  return self.ln(v)*m
def spanmask(lens,n):
 return torch.arange(n,device=lens.device)[None,:]<lens[:,None]
def quantize(x):
 return torch.cat([F.layer_norm(t.float(),(t.shape[-1],)) for t in x.split([1024,1024,1024,1024,2048],dim=-1)],-1).mul_(16).round_().clamp_(-127,127).to(torch.int8)
def padint(xs):
 u=nn.utils.rnn.pad_sequence(xs,batch_first=True)
 return u.to(torch.bfloat16)/16.,spanmask(torch.tensor(list(map(len,xs)),device=u.device),u.size(1))

