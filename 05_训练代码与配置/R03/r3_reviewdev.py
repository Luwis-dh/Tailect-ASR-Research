"""Same generated tokens, two sets of postprocessing. Extra silence is only synthetic dev1 stress."""
import torch,numpy as np,time,os,copy,hashlib,sys
from collections import Counter
from pathlib import Path as P
import r3_reviewengine as new
import r3_cand2 as c
import engine
ac=c.ac
m=c.sp.m
class Records(new.Engine):
 def batch(self,xs,diagnostic=False):
  key=tuple(hashlib.sha256(x.tobytes()).hexdigest() for x in xs)
  if self.first:
   y=super().batch(xs,diagnostic=diagnostic)
   self.trace.append((key,copy.deepcopy(y)))
   return y
  saved,y=self.trace.pop(0)
  assert key==saved
  return y
 def two(self,xs):
  self.trace=[];self.first=True
  a=engine.Engine.recognize(self,xs)
  self.first=False
  b=new.Engine.recognize(self,xs)
  assert not self.trace
  return a,b
def metrics(z,rows):
 d=Counter()
 for item,r in zip(z,rows,strict=True):
  d.update({k:int(t)for k,t in m.score(dict(ref=r['ref'],hyp=item['hyp'],status=item['status'])).items()
   if k in ['n','delete','insert','errors','neg_miss','neg_extra','uncertain','failed','number_extra','number_miss','drop6','echo']})
  for key in ['used_parts','check_incomplete','restored_from_empty','critical_conflict','review_conflict','empty']:
   d['flag_'+key]+=int(bool(item.get(key)))
  d['pause_checked']+=int(bool(item.get('pause_check')))
 return dict(d)
def run(name,step):
 start=time.monotonic()
 root=P('runs')/('R03_recheck_'+name+'_'+step)
 assert name.isalnum() and step.isnumeric()
 root.mkdir(exist_ok=True,mode=0o700)
 assert not (root/'summary.json').exists()
 rows=c.sp.subset('dev1')
 tag='R03_'+name
 cfg=dict(identity=c.sp.seal(c.describe(tag,step)),script=ac.digest(__file__),engine=ac.digest(new.__file__),
          partition=ac.digest(c.sp.PART/'dev1.ids'))
 c.sp.bind(root/'binding.json',cfg)
 model=c.factory(tag,step)
 assert type(model)==engine.Engine
 model.__class__=Records
 groups=[]
 for r in sorted(rows,key=lambda x:x['sec']):
  x=ac.read_audio(r['a'])
  if len(x)<=25*16000 and len(list(engine.bounds(x,pauses=True)))>1:groups.append((r,x))
 # Fixed sample independent of hypotheses. Whole and silent lead / trail.
 z=[r for r in rows if r['group'] in ('scene','magic','yubao_sentence','douyin','ttrjs','luyin') and 2.45<=r['sec']<=6.95]
 z=sorted(z,key=lambda r:hashlib.sha256(('recheck-1'+r['id']).encode()).hexdigest())[:48]
 pool=[(r,ac.read_audio(r['a']))for r in z]
 sets={'natural_pause':groups,'control':pool,'leading_silence':[(r,np.pad(x,(112000,0)))for r,x in pool],
       'trailing_silence':[(r,np.pad(x,(0,112000)))for r,x in pool]}
 result={};done=0
 for g,items in sets.items():
  a=[];b=[]
  for i in range(0,len(items),12):
   before,after=model.two([x for r,x in items[i:i+12]])
   a+=before;b+=after;done+=len(before)
   ac.write(root/'progress.json',dict(step=done,total=sum(map(len,sets.values())),ts=time.time(),stage=g))
  rs=[r for r,x in items]
  res=dict(n=len(rs),before=metrics(a,rs),after=metrics(b,rs),same_tokens=True,
           text_changed=sum(m.norm(x['hyp'])!=m.norm(y['hyp'])for x,y in zip(a,b)),
           display_changed=sum(x['hyp']!=y['hyp'] for x,y in zip(a,b)),
           status_changed=sum(x['status']!=y['status'] for x,y in zip(a,b)))
  print('[COMPARE]',g,len(rs),res['text_changed'],res['display_changed'],flush=True)
  result[g]=res
 ac.write(root/'summary.json',dict(config=cfg,result=result,elapsed=time.monotonic()-start))
if __name__=='__main__':
 assert __debug__
 os.umask(0o077);new.tests();run(sys.argv[1],sys.argv[2])
