"""Acoustically selected time cues. No target spelling until a region has actually been selected."""
from sonar8 import Sonar,Index,torch,np,sha,D,R
from evidence8 import Encoder
from listener8 import spanmask
import math
CHANNEL='soundThin'
class Focus:
 def __init__(self,index,channel=CHANNEL):
  self.index=index
  self.ear=Sonar(index,[channel])
  self.rule=self.ear.rules[0]
  assert not self.ear.project and not self.ear.s.c
 def install(self,x):
  self.ear.install(x)
  assert self.index.table is None and self.index.text is None
 @torch.inference_mode()
 def batch(self,h,mask):
  # Coarse screen by co-located evidence, then a portable classifier, then at most six memories.
  d=self.index.batch(h,mask)
  ft,raw,t=self.ear.s.batch(h,mask,d=d)
  assert 'letter' not in d and 'b' not in d
  b,n=raw.shape
  pre,cols=raw.topk(min(14,n),1)
  i=torch.arange(b,device=h.device)[:,None]
  x=ft[i,cols].cpu().numpy()
  scores=self.rule(x.reshape(-1,x.shape[-1])).reshape(x.shape[:2])
  weighted=torch.as_tensor(scores,device=h.device)+.001*pre
  val,best=weighted.topk(min(6,n),1)
  sel=cols[i,best]
  loc=t[i,sel]
  a=[]
  for k in ['gridA','gridB','a']:
   z=d[k]/4. if k!='a' else (d[k]-.32)*4.
   mx,when=z.masked_fill(~mask[...,None],-80.).max(1)
   center=z[i,loc,sel]
   a+=[center,mx[i,sel],((when[i,sel]-loc).abs()/8.).clamp(0,2)]
  # Keep the original 16-dimensional protocol but replace lexical signals by calibrated audio evidence.
  duration=mask.sum(1,keepdim=True).float().clamp_min(1.)
  a.extend([val/3.,raw[i,sel]/4.,(val-val[:,:1])/4.,(raw[i,sel]-pre[:,:1])/4.,
    loc/duration,(duration/100.).expand_as(val),best.float()/8.])
  info=torch.stack(a,-1).clamp(-4.,4.)
  return sel,loc,info,val
def frame(h):
 return torch.ones(1,len(h),device=h.device,dtype=torch.bool)

