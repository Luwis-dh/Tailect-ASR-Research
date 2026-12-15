"""Counterfactual scores conditional on the learned memory at actual acoustic positions.
The retrieval condition is chosen from the full bank. It never sees which word is being compared.
The ordinary model remains untouched outside this single likelihood re-evaluation.
"""
from mem8 import openlearner
from lesson8 import cues
from choice8 import build,span_delta
from voice8 import rank,encode_targets
import torch,numpy as np
class Examiner:
 def __init__(self,base,name='mentorReal'):
  self.l,self.spec=openlearner(name,base)
  assert self.spec['engine']=='v51'
  self.l.enable(False);self.name=name
 def configure(self,words):
  self.words=words;self.labels=[self.l.tok.encode(w,add_special_tokens=False) for w in words]
 def cue(self,d,mode):
  if mode=='free':return [],{}
  x={k:d[k][None] for k in ('gridA','gridB','a','b')}
  n=len(d['a']);valid=torch.ones((1,n),device='cuda',dtype=torch.bool)
  model='audio' if mode=='sound' else 'script' if mode=='script' else 'normal'
  selected,pos,val=cues(x,valid,mode=model)
  slots=[];sites={}
  for index,at,f in zip(selected[0].tolist(),pos[0].tolist(),val[0].tolist(),strict=True):
   if mode=='shift':at=(at+n//2)%n
   slots.append((at,self.labels[index],f))
   sites[self.words[index]]=(at,f[-4]*5.)
  return slots,sites
 @torch.inference_mode()
 def evaluate(self,feature,d,row,mode='normal'):
  if not row['offers'] or 'll' not in row['offers'][0]:return
  assert mode in ('normal','shift','free','script','sound')
  paths,sites=self.cue(d,mode)
  seq=encode_targets(self.l.e,build(row['raw'],row['offers']))
  raw=self.l.merge([feature],[paths],layout=self.spec['layout'])[0]
  outputs=[]
  self.l.enable(True)
  try:
   chunk=max(1,3600//(len(raw)+max(map(len,seq))))
   for j in range(0,len(seq),chunk):
    q=seq[j:j+chunk]
    p=rank(self.l.e,[raw]*len(q),q)
    outputs.extend(np.split(torch.cat(p).cpu().numpy(),np.cumsum(list(map(len,q)))[:-1]))
  finally:self.l.enable(False)
  assert len(outputs)==len(row['offers'])+1
  for j,z in enumerate(row['offers'],1):
   vec=span_delta(outputs[0],outputs[j],seq[0],seq[j])
   k=sites.get(z['word'])
   vec.extend([float(bool(k)),abs(z['loc']-k[0]) if k else 99.,float(k[1]) if k else -99.])
   z.setdefault('second',{})[mode]=[float(v) for v in vec]
def grade(z,strategy,mode='normal'):
 from decision8 import values
 from choice8 import clamp
 h=values(z,'manual')
 if strategy=='manual':return h
 extra=z['second'][mode]
 ll,body,tail,low,penalty,chars,first,present,gap,peak=extra
 support=ll-z['ll']
 if strategy=='absolute':return h+support
 if strategy=='direct':return .15*h+.85*ll
 if strategy=='soft':return h+.55*clamp(support,-4.,4.)
 if strategy=='here':
  return h+.6*clamp(support,-4.,4.) if present and gap<=5 else h
 if strategy=='firm':return max(h,min(ll,h+.8*clamp(support,0.,4.)))
 if strategy=='language':return .55*h+.45*ll+.125*clamp(z['txt'],-4.,6.)
 if strategy=='credit':
  return h+.65*clamp(support-.5,-2.,5.) if present and gap<=4 else min(h,.5*h+.5*ll)
 if strategy=='cautious':return min(h+.50*clamp(support,-2.,3.),.65*h+.35*ll+.35)
 if strategy=='strip':return h+.65*clamp(ll-z['second']['free'][0],-3.,4.)
 if strategy=='relative':return h+.65*clamp(ll-z['second']['shift'][0],-3.,4.)
 raise ValueError('second pass')

