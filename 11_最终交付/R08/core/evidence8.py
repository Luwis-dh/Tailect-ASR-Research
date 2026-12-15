"""Word-independent R08 acoustic evidence, plus a separate spelling-conditioned channel."""
from pathlib import Path
import sys,time,hashlib
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from ear8 import R,D,sha,readmodel,VOICE,Spotter,Encoder,readbank
from word8 import ctc_table,local_ctc
from listener8 import spanmask
G=R/'rival/grid8'
sys.path.insert(0,str(G))
from gridapi8 import GridScorer
def permutation(words,mode):
 n=len(words)
 if not mode or mode=='normal':return list(range(n))
 if n<=1:raise ValueError('at least two entries')
 if mode=='swap':return [(j-1)%n for j in range(n)]
 if mode=='salt':
  p=sorted(range(n),key=lambda j:hashlib.sha256(('R08-fixed-swap8|'+words[j]).encode()).hexdigest())
  ix=[None]*n
  for i,j in enumerate(p):ix[j]=p[i-1]
  assert all(i!=j for i,j in enumerate(ix))
  return ix
 raise ValueError('invalid mode')
class Index:
 def __init__(self,encoder=None,grids=('gridA',),patch='manyA',background=640):
  self.encoder=encoder or Encoder()
  self.patch=Spotter(patch,self.encoder)
  self.grids={n:GridScorer(G/(n+'.pt'),device='cuda',hear_sha=sha(D/(VOICE+'.pt'))) for n in grids}
  self.n=background;self.words=[]
  self.null=readmodel('null8_'+str(background))
  assert self.null['version']==sha(D/(VOICE+'.pt'))
  self.background=list(self.null['z'].split(self.null['lengths']))
  self.background.sort(key=len)
 @torch.inference_mode()
 def configure(self,config,mode='normal'):
  self.words,self.entries,x=readbank(config,self.encoder.fmt)
  if not self.words:return
  self.install(x[permutation(self.words,mode)],self.words)
 @torch.inference_mode()
 def install(self,x,words=None):
  # Audio-only mode does not even receive word lengths, only a support tensor.
  self.words=list(words) if words else []
  self.num=len(x)
  assert self.num and (not words or len(words)==len(x))
  x=x.cuda().float()
  for op in self.grids.values():op.register(x)
  q=self.patch.net
  self.keys,self.bias=q.key(x)
  self.text=q.text(q.charids(words,'cuda')) if words else None
  self.table=ctc_table(words,self.encoder.alphabet,'cuda') if words else None
  values=[]
  for j in range(0,len(self.background),36):
   arr=self.background[j:j+36];u=nn.utils.rnn.pad_sequence(arr,batch_first=True).cuda().float()
   mask=spanmask(torch.tensor(list(map(len,arr)),device='cuda'),u.size(1))
   k=q.search(u,mask)
   rows=[q.match(k,self.keys,self.bias)]
   if self.text is not None:rows+=[k@self.text.T]
   out=torch.stack(rows,0).amax(3).masked_fill(~mask[None,:,:,None],-1.).amax(2)
   values.append(out)
  z=torch.cat(values,1);self.q0,self.q1=torch.quantile(z,torch.tensor([.45,.985],device='cuda'),dim=1)
  self.amps=(.07+self.q1-self.q0).clamp_min(.10)
 @torch.inference_mode()
 def batch(self,h,m):
  q=self.patch.net;u=q.search(h,m)
  a=q.match(u,self.keys,self.bias)
  out=dict(a=a.amax(2),rate=a.argmax(2))
  out['an']=(out['a']-self.q0[0])/self.amps[0]
  if self.text is not None:
   b=u@self.text.T
   out['b']=b.amax(2);out['bn']=(out['b']-self.q0[1])/self.amps[1]
  for name,op in self.grids.items():out[name]=op(h,m)
  return {k:v.masked_fill(~m[...,None],-30.) for k,v in out.items()}
 @torch.inference_mode()
 def listen(self,h):
  a=self.batch(h[None],torch.ones(1,len(h),device=h.device,dtype=torch.bool))
  res={k:v[0] for k,v in a.items()}
  if self.text is not None:
   logits=F.linear(h.float(),*self.encoder.head)
   res['letter']=local_ctc(logits,*self.table)
   res['logits']=logits
  return res
def average(raw,grids):
 return sum(raw[n]*v for n,v in grids.items())/sum(grids.values())
def soundscore(d,grids,scale=3.):
 g=average(d,grids)
 a=d['an']
 return g.amax(-2)+scale*(a.amax(-2)-1.)
def matrix(d,grids,scale=3.):
 g=average(d,grids)
 a=d['an'];t=d['bn'];p=d['letter']
 # Local max within + or - two frames prevents combining sounds at distant locations.
 q=torch.stack([g,a,t]).transpose(1,2)
 v=F.max_pool1d(q,5,1,2).transpose(1,2)
 j=.5*(q.transpose(1,2)+v)
 score=g.amax(0)+scale*(a.amax(0)-1.)
 track=j[0]+scale*(j[1]-1.)+8*(j[2]-1.)
 power=p.sum(0).clamp_min(1e-10).log()
 fields=torch.stack([g.amax(0),g.argmax(0).float(),a.amax(0),a.argmax(0).float(),t.amax(0),t.argmax(0).float(),power,p.argmax(0).float(),score,track.amax(0),track.argmax(0).float(),d['a'].amax(0),d['b'].amax(0)])
 return fields.T.cpu().numpy(),torch.cat([v,track[None]],0).cpu().numpy()
