"""Additive dialect branch inside the single encoder-to-decoder audio connection."""
import torch
from torch import nn
from torch.nn import functional as F
from pathlib import Path
import types
class Bridge(nn.Module):
 def __init__(self,n=384):
  super().__init__()
  self.down=nn.Linear(4096,n)
  self.stem=nn.Sequential(nn.LayerNorm(n),nn.GELU(),nn.Dropout(.1),nn.Linear(n,n))
  self.post=nn.LayerNorm(n)
  self.up=nn.Linear(n,2048,bias=False)
  nn.init.zeros_(self.up.weight)
 def hidden(self,x):
  a,b,y=x.split([1024,1024,2048],dim=-1)
  f=torch.cat([F.layer_norm(t.float(),(t.size(-1),)).to(self.down.weight.dtype) for t in (a,b,y)],dim=-1)
  h=self.down(f)
  return self.post(h+self.stem(h))
 def forward(self,x):
  h=self.hidden(x)
  return self.up(h)*.006,h

class Dialect:
 def __init__(self,engine,weights=None,gain=None):
  self.engine=engine
  self.t=t=engine.w.model.thinker
  self.orig=t.get_audio_features
  self.calls=0;self.gain=0.
  if weights is not None:self.load(weights,gain)
 def load(self,weights,gain=None):
  state=torch.load(weights,weights_only=True,map_location='cpu')
  self.net=Bridge().eval()
  self.net.load_state_dict(state['net'])
  self.net.cuda().bfloat16()
  self.gain=state.get('gain',1.) if gain is None else gain
  return self
 def install(self):
  def attached(t,*args,**kwargs):
   self.calls+=1
   if not self.gain:return self.orig(*args,**kwargs)
   parts=[]
   handles=[t.audio_tower.layers[i].register_forward_hook(lambda m,a,o:parts.append(o[0])) for i in [15,21]]
   try:y=self.orig(*args,**kwargs)
   finally:
    for hook in handles:hook.remove()
   delta,_=self.net(torch.cat(parts+[y],dim=-1))
   return y+delta.to(y.dtype)*self.gain
  self.t.get_audio_features=types.MethodType(attached,self.t)
  return self
 def remove(self):self.t.get_audio_features=self.orig
