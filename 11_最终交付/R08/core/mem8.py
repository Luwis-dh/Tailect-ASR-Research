"""Interleave a short learned record of each likely word into the acoustic sequence.
No spelling is forced during generation. An empty list bypasses the new input path.
"""
import sys,torch,math,os
from pathlib import Path
from torch import nn
from torch.nn import functional as F
from voice8 import PRE,POST,SPEECH,EOS,PAD,model,rank
from ear8 import R,D,sha
class Delta(nn.Module):
 def __init__(self,linear,rank):
  super().__init__()
  self.orig=linear
  self.down=nn.Parameter(torch.empty(rank,linear.in_features,device=linear.weight.device))
  self.up=nn.Parameter(torch.zeros(linear.out_features,rank,device=linear.weight.device))
  nn.init.kaiming_uniform_(self.down,a=math.sqrt(5))
  self.active=True
 def forward(self,x):
  out=self.orig(x)
  if not self.active:return out
  return out+F.linear(F.linear(x,self.down.to(x.dtype)),self.up.to(x.dtype))*2.
class Mark(nn.Module):
 def __init__(self,width=2048):
  super().__init__()
  self.tag=nn.Sequential(nn.Linear(16,144),nn.LayerNorm(144),nn.SiLU(),nn.Linear(144,width))
  self.role=nn.Embedding(10,width)
  self.read=nn.Sequential(nn.Linear(width,224),nn.SiLU(),nn.Linear(224,width))
  self.level=nn.Parameter(torch.tensor(1.))
  self.mix=nn.Linear(16,1)
  nn.init.zeros_(self.mix.weight)
  nn.init.zeros_(self.mix.bias)
 def forward(self,z,role,vals):
  a=z.float()
  v=vals.float().clamp(-4.,4.)
  # role zero is a non-word marker. Other slots carry embeddings in label order.
  t=self.tag(v)*.022+self.role(role.clamp(0,9))*.0045
  word=(a*self.level+self.read(F.layer_norm(a,(a.size(-1),)))*.005)*(1.+.48*self.mix(v).tanh())
  return torch.where(role[:,None]==0,t,word+.32*t).to(z.dtype)
class Learner:
 def __init__(self,e,rank=8,layers=22):
  self.e=e;self.t=e.w.model.thinker;self.tok=e.w.processor.tokenizer
  self.t.requires_grad_(False);self.encoder=Mark().cuda()
  self.delta={};self.p={}
  if rank:
   for i in range(len(self.t.model.layers)-layers,len(self.t.model.layers)):
    obj=self.t.model.layers[i].self_attn
    for label in ['q_proj','v_proj','o_proj']:
     orig=getattr(obj,label);assert not isinstance(orig,Delta)
     mod=Delta(orig,rank);setattr(obj,label,mod)
     name='layer.%d.%s'%(i,label);self.delta[name]=mod
     self.p[name+'.up']=mod.up;self.p[name+'.down']=mod.down
  for k,p in self.encoder.named_parameters():self.p['encoder.'+k]=p
  self.spec=dict(rank=rank,layers=layers)
 def store(self):
  return {n:p.detach() for n,p in self.p.items()}
 @torch.no_grad()
 def restore(self,d):
  assert self.p.keys()==d.keys()
  for k,v in d.items():
   p=self.p[k];assert v.shape==p.shape and torch.isfinite(v).all()
   p.copy_(v)
 def enable(self,active):
  for v in self.delta.values():v.active=active
 def merge(self,raw,lists,layout='inline'):
  # Each cue is (integer position, token list, 16 real-valued features).
  assert len(raw)==len(lists)
  z=torch.cat(raw).cuda()
  ids=[];roles=[];vec=[];order=[];lengths=[];ofs=0
  for audio,words in zip(raw,lists):
   start=len(order);cursor=0
   for loc,tok,feat in sorted(words,key=lambda r:r[0]):
    at=max(0,min(len(audio),int(loc)+1)) if layout=='inline' else len(audio)
    order.extend(range(ofs+cursor,ofs+at));cursor=at
    stop=min(12,len(tok))
    order.extend(range(len(z)+len(ids),len(z)+len(ids)+stop+1))
    ids.extend([PAD]+list(tok[:stop]));roles.extend(range(stop+1));vec.extend([feat]*(stop+1))
   order.extend(range(ofs+cursor,ofs+len(audio)));ofs+=len(audio);lengths.append(len(order)-start)
  if ids:
   w=self.t.get_input_embeddings()(torch.tensor(ids,device='cuda',dtype=torch.long))
   v=torch.tensor(vec,device='cuda',dtype=torch.float32)
   u=self.encoder(w,torch.tensor(roles,device='cuda'),v)
   z=torch.cat([z,u])
   z=z.index_select(0,torch.tensor(order,device='cuda'))
  return list(z.split(lengths))
@torch.inference_mode()
def fromtape(e,waves,audios,diagnostic=True):
 # Substitute exactly these acoustic states on the frozen, standard generation path.
 assert len(waves)==len(audios)
 t=e.w.model.thinker;orig=t.get_audio_features;processor=e.w.processor
 states=torch.cat(audios).cuda().to(torch.bfloat16)
 inp=[PRE+[SPEECH]*len(x)+POST for x in audios];width=max(map(len,inp))
 ids=torch.tensor([[PAD]*(width-len(s))+s for s in inp],device='cuda')
 used=[]
 def audio(*a,**kw):used.append(True);return states
 class Processor:
  def __getattr__(self,k):return getattr(processor,k)
  def __call__(self,*a,**kw):
   z=processor(*a,**kw)
   z['input_ids']=ids;z['attention_mask']=(ids!=PAD).long()
   return z
 # Replace before the guard captures prefix width. Caps apply to newly generated tokens only.
 t.get_audio_features=audio;e.w.processor=Processor()
 try:result=e.batch(waves,diagnostic=diagnostic)
 finally:t.get_audio_features=orig;e.w.processor=processor
 assert len(used)==1
 return result
def openlearner(name,e=None):
 z=torch.load(D/(name+'.pt'),map_location='cpu',weights_only=True)
 e=e or model(z['spec']['engine'])
 l=Learner(e,**z['spec']['adapter']);l.restore(z['state']);l.encoder.eval()
 for p in l.p.values():p.requires_grad_(False)
 return l,z['spec']
