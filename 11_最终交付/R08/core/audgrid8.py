"""Independent projection and grid inference. Requires weights only, no corpus files."""
import torch,math,base64,hashlib
import numpy as np
from torch.nn import functional as F
from ear8 import D,R,sha,encode8,nets,engine,resample
from evidence8 import G
from gridnet8 import Grid
PCA=D/'acoustics8.pt'
def unitload(name):
 z=torch.load(D/(name+'.pt'),weights_only=True,map_location='cpu')
 a=z['spec'];mode=a['mode']
 assert mode in ['early','late','all','joined'] and a['base']==sha(D/'hearB.pt') and sha(PCA)==a['pca']
 m=Grid(dim=a['layer'])
 m.load_state_dict(z['net'])
 return m.cuda().eval().requires_grad_(False),mode
def inputs(x,mode):
 if mode=='early':return x[...,:384]/24.
 if mode=='late':return x[...,256:640]/24.
 if mode=='all':return x[...,:640]/24.
 if mode=='joined':return torch.cat([x[...,:640]/24.,x[...,640:]],-1)
 raise ValueError(mode)
class Project:
 def __init__(self):
  o=torch.load(PCA,map_location='cpu',weights_only=True)
  assert o['parts']==[1024]*4+[2048] and o['dim']==128 and o['version']=='U8-1'
  self.parts=o['parts'];self.digest=sha(PCA)
  self.params=[(t['center'].cuda(),t['w'].cuda()) for t in o['params']]
 @torch.inference_mode()
 def __call__(self,q):
  assert q.dtype==torch.int8 and q.size(-1)==6144
  v=[]
  for z,(u,w) in zip(q.split(self.parts,-1),self.params):
   h=(z.float().mul_(1./16)-u)@w
   v.append(F.normalize(h,dim=-1)*math.sqrt(128))
  return (torch.cat(v,-1)*24.).round().clamp_(-127,127).to(torch.int8)
 @torch.inference_mode()
 def frames(self,encoder,x):
  z=encode8(encoder.w,[x])[0]
  xx=z[None,:,:].bfloat16()/16.
  with torch.autocast('cuda',dtype=torch.bfloat16):
   h=encoder.hear(xx,torch.ones(xx.shape[:2],device='cuda',dtype=torch.bool))[0]
  return h.half().float(),self(z)
 @torch.inference_mode()
 def reference(self,wrapper,x):
  z=encode8(wrapper,[x])[0]
  a,b=nets.wordrange(x)
  l=min(len(z)-1,int(a*13/16000));r=max(l+1,round(b*13/16000))
  return resample(self(z)[l:r],16)
 def pack(self,entry,t):
  assert t.shape==(16,640) and t.dtype==torch.int8
  raw=base64.b64encode(t.cpu().numpy().tobytes()).decode()
  check=hashlib.sha256((self.digest+'|'+entry['digest8']+'|'+raw).encode()).hexdigest()
  return dict(unit=raw,checksum=check)
 def unpack(self,entry):
  t=entry['unit']
  assert len(t)==13656 and entry['checksum']==hashlib.sha256((self.digest+'|'+entry['digest8']+'|'+t).encode()).hexdigest()
  return torch.from_numpy(np.frombuffer(base64.b64decode(t,validate=True),dtype='i1').copy().reshape(16,640))

