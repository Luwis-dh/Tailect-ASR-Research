"""Focus decoder keeps the detector agnostic to the registration label even in the normal branch."""
from talk8 import Speller,torch
from focus8 import Focus,CHANNEL,frame
from evidence8 import permutation
from ear8 import readbank,R,sha,D
class Selected(Speller):
 def __init__(self,name,config,mode='normal',threshold=-.50):
  assert mode in ('normal','alias','wrong','aliaswrong','swap','aliasswap','free')
  super().__init__(name,config,'alias')
  self.mode=mode
  if not mode.startswith('alias'):
   self.lookup={w:w for w in self.words};self.names=list(self.words)
   self.ids=[self.net.tok.encode(k,add_special_tokens=False) for k in self.names]
  assert self.spec['lessons']['version']==sha(R/'core/focus8.py')
  self.focus=Focus(self.index,self.spec['lessons']['channel'])
  self.threshold=threshold
  if self.words:
   w,_,x=readbank(config,self.index.encoder.fmt)
   assert w==self.words
   if mode in ('wrong','aliaswrong','swap','aliasswap'):x=x[permutation(w,'salt' if 'wrong' in mode else 'swap')]
   self.focus.install(x)
 @torch.inference_mode()
 def retrieve(self,x):
  if not self.words or self.mode=='free':return [],[]
  h=self.index.encoder.frame(x)
  z=self.focus.batch(h[None],frame(h));plan=[];view=[]
  for i,t,v,s in zip(*[r[0].tolist() for r in z]):
   if s<self.threshold:continue
   plan.append((t,self.ids[i],v));view.append((t,self.names[i]))
  return plan,view

