"""Deployable R08. Configuration changes are versioned by a separate, immutable policy file."""
from listen8 import Engine,likely_equal,engine,detach,D,R,torch,sha
from repair8 import expand,compute
from word8 import stripped
from sonar8 import Sonar
from forest8 import openrule
from augment8 import additional,add
from combine8 import mark,infer
from pathlib import Path
import json
CONFIG=D/'decision8.json'
def settings(path=CONFIG):
 d=json.loads(path.read_text(encoding='utf8'))
 assert set(d)=={'style','threshold','show','alert','detector','gate','revision'}
 assert type(d['revision'])==str and d['revision'].isalnum()
 for k in ('detector','gate'):assert d[k].isalnum()
 for k in ('threshold','show','alert'):assert -20.<d[k]<20.
 return d
def acoustic(e,x,r,h,feature):
 if h is None or not e.words:return dict(original=r['hyp'],raw=stripped(r['hyp']),aligned=False,offers=[],kept=[],status=r['status'],alerts=[])
 unit=None
 if isinstance(h,tuple):h,unit=h
 d=e.index.listen(h)
 if e.mode=='script':
  for k in e.grids:d[k]=torch.full_like(d[k],-1.)
  d['an']=torch.full_like(d['an'],.8);d['a']=torch.full_like(d['a'],.27)
 hyp=stripped(r['hyp']).strip()
 rec=expand(hyp,e.words,e.alphabet,e.index.encoder.alphabet,d,e.grids)
 rec.update(status=r['status'],original=r['hyp'],
    caution=bool(r.get('used_parts') or r.get('critical_review') or r.get('check_incomplete') or r.get('recovered') or '[听不清]' in r['hyp']),
    replay=likely_equal(x,h,e.lookup),alerts=[])
 if e.mode!='script':
  if e.panel_joint:
   raw,scores,location=e.checker.listen(h,unit,d)[0].cpu().numpy()
   mark(rec,e.words,scores,location)
  else:
   _,_,location,scores=e.checker.listen(h,unit=unit,d=d)
   mark(rec,e.words,scores[e.options['detector']],location)
 if rec['offers'] and feature is not None and not rec['caution'] and len(hyp)<=166 and rec['status']=='ok' and not rec['replay']:
  try:compute(e.original,[rec],[feature])
  except ValueError as err:
   if str(err) not in ('special token','length'):raise
   rec['caution']=True
 return rec
class Release(Engine):
 def __init__(self,config=None,backbone=None,base='v51',mode='normal',options=None):
  self.options=options if options is not None else settings()
  self.checker=None
  super().__init__(config,backbone,base=base,mode=mode)
  self.rule=openrule(self.options['gate'])
  self.reader=additional(self.rule)
  from court8 import Court
  from orderdev8 import Synchronized
  from edgetest8 import Similar
  groups=[k for k in (Court,Synchronized,Similar) if self.options['detector'] in k.choices]
  assert len(groups)<=1
  branch=groups[0] if groups else Sonar
  self.panel_joint=branch is not Sonar
  self.checker=branch(self.index,[self.options['detector']])
  self.prepare()
 def encode_sound(self,x):
  if self.checker.project is not None and self.mode!='script':
   return self.checker.project.frames(self.index.encoder,x)
  return self.index.encoder.frame(x)
 def prepare(self):
  if self.lookup and self.checker is not None:
   unit=None
   if self.checker.project is not None:
    from earside8 import side
    unit=side(self.checker.project,self.index.entries,self.mode)
   self.checker.install(self.lookup['refs'],unit,install=False)
 def configure(self,config,mode='normal'):
  super().configure(config,mode)
  self.prepare()
 @torch.inference_mode()
 def process(self,x,base,feature,h,start=0.):
  if h is None or not self.words:return base['hyp'],[],None
  rec=acoustic(self,x,base,h,feature)
  if rec['offers'] and 'll' in rec['offers'][0]:
   a=self.reader.evidence(rec['raw'],rec['offers']) if self.reader is not None else None
   add(self.rule,rec,a)
  y,hits=infer(rec,self.words,len(x)/16000.,start,self.options)
  return y,hits,rec

