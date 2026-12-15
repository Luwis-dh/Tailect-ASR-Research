"""Second acoustic front end, independently pretrained without transcript training.
No ASR prompt or language path. Only SHA-pinned local files. CPU-to-GPU transfer per waveform.
"""
import torch,numpy as np,time,math,hashlib
from pathlib import Path
from torch.nn import functional as F
from torch import nn
from fetchhalf8 import HOME,FILES,REV,check
from ear8 import engine,nets,D,R,sha
from terms8 import resample
TAPS=(3,5,7,9,11)
EIG=112
PROJ=D/'sslwhite8.pt'
class Syllable:
 def __init__(self,project=True,device='cuda'):
  from transformers import HubertModel
  assert all(check(HOME/f) for f in FILES)
  self.net,report=HubertModel.from_pretrained(str(HOME),local_files_only=True,weights_only=True,
                   attn_implementation='sdpa',output_loading_info=True)
  assert not report['missing_keys'] and not report['mismatched_keys'] and not report['error_msgs'],[(k,len(v)) for k,v in report.items()]
  self.device=device
  self.net.eval().requires_grad_(False).to(device)
  if device.startswith('cuda'):self.net.to(torch.float16)
  self.fp=self.net.feature_extractor.conv_layers[0].conv.weight.dtype
  if project:
   z=torch.load(PROJ,map_location='cpu',weights_only=True)
   assert z['model']==REV and z['layers']==TAPS and z['size']==EIG
   self.rotation=[(a.to(device),b.to(device)) for a,b in z['params']]
   self.digest=sha(PROJ)
 def prepare(self,waves):
  v=[]
  for x in waves:
   if len(x)<400:x=np.pad(x,(0,400-len(x)))
   assert x.ndim==1 and np.isfinite(x).all()
   v.append(torch.from_numpy(((x-x.mean())/math.sqrt(x.var()+1e-7)).astype(np.float32)))
  sizes=[len(x) for x in v]
  a=nn.utils.rnn.pad_sequence(v,batch_first=True).to(self.device,self.fp)
  return a,sizes
 @torch.inference_mode()
 def raw(self,waves,plain=False):
  a,size=self.prepare(waves)
  n=torch.tensor(size,device=self.device)
  valid=(torch.arange(a.size(1),device=a.device)[None,:]<n[:,None]).long()
  op=self.net.feature_extractor.conv_layers[0].layer_norm
  origin=op.forward
  # Never let w2v group normalisation include other examples' end padding.
  def corrected(t):
   y=torch.zeros_like(t)
   for j,l in enumerate(size):
    c=(l-10)//5+1;y[j:j+1,:,:c]=origin(t[j:j+1,:,:c])
   return y
  if len(waves)>1:op.forward=corrected
  try:out=self.net(a,attention_mask=None if plain else valid,output_hidden_states=True)
  finally:op.forward=origin
  lens=[(s-400)//320+1 for s in size]
  assert max(lens)==out.last_hidden_state.size(1) and len(out.hidden_states)==13
  v=torch.cat([t for j,t in enumerate(out.hidden_states) if j in TAPS],-1)
  return [v[j,:l] for j,l in enumerate(lens)]
 @torch.inference_mode()
 def whiten(self,h):
  parts=[(z.float()-a)@b for z,(a,b) in zip(h.split(768,-1),self.rotation,strict=True)]
  return torch.cat([F.normalize(v,dim=-1)*math.sqrt(EIG) for v in parts],-1)
 @torch.inference_mode()
 def embed(self,wave,lengths=None):
  xx=self.raw(wave)
  v=self.whiten(torch.cat(xx)).split(list(map(len,xx)))
  # Training preserves the original Qwen timing anchors at ~13 Hz. Full-rate descriptors
  # are also accessible for retrieval without Qwen using lengths=None.
  if lengths is not None:
   assert len(v)==len(lengths)
   v=[F.adaptive_avg_pool1d(e.T[None],int(n))[0].T for e,n in zip(v,lengths)]
  return [(e*23.).round().clamp(-127,127).to(torch.int8) for e in v]
 @staticmethod
 def signal(x):
  # Approximate frame count only for independently re-encoded demonstrations.
  m=(len(x)+159)//160
  return max(1,(m//100)*13+(m%100+7)//8)
 @staticmethod
 def single(v,x):
  a,b=nets.wordrange(x)
  i=min(len(v)-1,int(a*13/16000))
  j=max(i+1,round(b*13/16000))
  return resample(v[i:j],16)
 @torch.inference_mode()
 def reference(self,x):
  return self.single(self.embed([x],[self.signal(x)])[0],x)

