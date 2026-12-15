"""Latent word memory. Centers and keys are frozen. Each frame reads a
soft mixture of word vectors and a null entry. There is no emitted dictionary ID."""
from fusion import *
class Lexical(nn.Module):
 def __init__(self,n):
  super().__init__()
  self.register_buffer('mu',torch.zeros(2048))
  self.register_buffer('sd',torch.ones(2048))
  self.register_buffer('keys',torch.empty(n*3,2048))
  self.register_buffer('cut',torch.full((n,),.5))
  self.value=nn.Parameter(torch.randn(n,128)*.2)
  self.stem=nn.Sequential(nn.Linear(4096,256),nn.LayerNorm(256),nn.GELU(),nn.Dropout(.12))
  self.hidden=nn.Sequential(nn.Linear(384,384),nn.LayerNorm(384),nn.GELU())
  self.output=nn.Linear(384,2048,bias=False)
  nn.init.zeros_(self.output.weight)
 def proj(self,x):
  a=(x[:,:2048].float()-self.mu.float())/self.sd.float()
  return F.normalize(a.clamp(-4,4)).to(self.keys.dtype)
 def similarity(self,x):
  s=self.proj(x)@self.keys.T
  return s.view(len(s),-1,3).float().amax(-1)
 def forward(self,x):
  # Entry scores depend only on the current contextualized frame; no batch statistic.
  v=self.similarity(x)
  logits=(v-self.cut.float())*34
  weight=F.softmax(logits,dim=1).to(self.value.dtype)
  gate=torch.sigmoid(logits.amax(-1,keepdim=True))
  vector=weight@self.value
  h=self.stem(torch.cat([F.layer_norm(u.float(),(u.size(-1),)) for u in x.split([1024,1024,2048],-1)],-1).to(self.value.dtype))
  y=self.hidden(torch.cat([h,vector],-1))
  return (self.output(y)*(.008*gate)).to(x.dtype),gate
class WordDialect(Dialect):
 def load(self,weights,gain=None):
  state=torch.load(weights,weights_only=True,map_location='cpu')
  self.net=Lexical(len(state['net']['cut']))
  self.net.load_state_dict(state['net'])
  self.net.eval().cuda().bfloat16()
  self.gain=state.get('gain',1.) if gain is None else gain
  return self
