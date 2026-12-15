"""Experimental ASR using learned acoustic memory, single utterance only."""
from mem8 import openlearner,fromtape
from voice8 import features,prefix
from ear8 import readbank,Encoder,torch,engine,sha,D,R
from evidence8 import Index,permutation
from lesson8 import cues,rename
from sound8 import floor
import time,numpy as np
class Speller:
 def __init__(self,name,config,mode='normal',gate=None,threshold=None):
  assert mode in ('normal','alias','aliaswrong','aliasswap','script','wrong','swap','free','base')
  self.name=name;self.mode=mode;self.blind=mode.startswith('alias')
  self.net,self.spec=openlearner(name);prefix(self.net.e)
  self.w=self.net.e.w
  self.net.enable(mode!='base')
  self.index=Index(grids=['gridA','gridB'])
  words,entries,x=readbank(config,self.index.encoder.fmt)
  self.words=words
  self.lookup=rename(words) if self.blind else {w:w for w in words}
  self.names=[self.lookup[w] for w in words]
  self.ids=[self.net.tok.encode(k,add_special_tokens=False) for k in self.names]
  self.gate=None;self.threshold=threshold
  if not words:return
  # Blank the identity route when using made-up replacements. The dictionary names
  # may not influence the query embedding, retrieval, timing or choice of regions.
  if mode in ('wrong','aliaswrong','swap','aliasswap'):
   j=permutation(words,'salt' if 'wrong' in mode else 'swap')
   x=x[j]
  self.index.install(x,None if self.blind else words)
  if self.blind:assert self.index.text is None and self.index.table is None
  if gate:
   from sonar8 import Sonar
   self.gate=Sonar(self.index,[gate]);self.track=gate;assert self.gate.project is None
   self.gate.install(x,install=False)
   assert threshold is not None and self.blind
 @torch.inference_mode()
 def retrieve(self,x):
  if not self.words or self.mode in ('base','free'):return [],[]
  q=self.index.encoder.frame(x)
  m=torch.ones(1,len(q),device='cuda',dtype=torch.bool)
  d=self.index.batch(q[None],m)
  if self.blind:d['b']=torch.full_like(d['a'],.24)
  cm='audio' if self.blind else self.mode
  chosen,p,z=cues(d,m,mode=cm)
  accept=None
  if self.gate is not None:
   _,_,_,y=self.gate.listen(q,d={k:v[0] for k,v in d.items()})
   accept=y[self.track]>=self.threshold
  plan=[];view=[]
  for i,t,v in zip(chosen[0].tolist(),p[0].tolist(),z[0].tolist()):
   if accept is not None and not accept[i]:continue
   plan.append((t,self.ids[i],v));view.append((t,self.names[i]))
  return plan,view
 @torch.inference_mode()
 def transcribe(self,x):
  rows=[];last=False
  for a,b,hard in engine.bounds(x,pauses=False):
   tic=time.perf_counter();y=x[a:b]
   if floor(y) or len(y)<1600:
    r=dict(hyp='[听不清]',tokens=0,status='silent',empty=True)
   else:
    plan,slots=self.retrieve(y)
    states=features(self.net.e,[y])
    u=self.net.merge(states,[plan],layout=self.spec['layout'])
    r=fromtape(self.net.e,[y],u)[0]
   text=r['hyp']
   if last:text='[不确定]'+text
   if hard:text+='[不确定]'
   rows.append(dict(start=round(a/16000.,4),end=round(b/16000.,4),hyp=text,status=r['status'],
             elapsed=round(time.perf_counter()-tic,4),tokens=r.get('tokens',0),empty=r.get('empty',False)))
   last=hard
  return engine.combine(rows)

