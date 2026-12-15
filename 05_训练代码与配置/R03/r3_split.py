"""Immutable split guard. No test support. Validation and model comparison only."""
from pathlib import Path as P
import hashlib,json,os,time,re
import accept as ac
import r3_uncertainty as guard
from collections import Counter
import R02_metrics as m
PART=P('runs/R03_partition')
def seal(x):
 return hashlib.sha256(json.dumps(x,ensure_ascii=False,sort_keys=True,separators=(',',':')).encode()).hexdigest()
def verified():
 assert __debug__
 z,parts=guard.partition(PART)
 doc=ac.read(PART/'summary.json')
 assert ac.digest(ac.D/'validation.jsonl')==guard.VALIDATION
 return z,parts,doc
def subset(scope,*,authorization=None):
 z,parts,doc=verified()
 if scope=='lock':
  assert authorization and authorization.get('scope')=='lock' and authorization.get('protocol')==guard.PROTOCOL
  assert authorization.get('partition_sha256')==guard.PARTITION
  assert set(authorization.get('models',{}))=={'v51','r02','base','new'}
  assert authorization.get('freeze_sha256')==ac.digest('state/R03_frozen.json')
 else:assert scope in ('dev1','dev2')
 wanted=parts[scope]
 assert scope=='lock' or not (parts['lock']&wanted)
 # Only selected lines are parsed. Metadata contains anonymized training text matches.
 md=ac.read(ac.A/'validation_private.json')
 tr={x[4] for x in ac.read(ac.A/'train_private.json')}
 rows=[]
 with (ac.D/'validation.jsonl').open() as h:
  for i,line in enumerate(h,1):
   if i not in wanted:continue
   q=json.loads(line);r=md[i-1]
   assert r[0]==i and r[1]==ac.group(q['audio']) and 0<r[2]<=30.001
   assert P(q['audio']).is_absolute() and P(q['audio']).is_relative_to(ac.D)
   t=q['text'].split('<asr_text>')[-1].strip()
   rows.append(dict(id='validation-'+str(i),group=r[1],sec=r[2],a=q['audio'],ref=t,seen=r[4] in tr,in_source_train=r[4] in tr))
 assert len(rows)==len(wanted) and i==len(md)==6234
 assert dict(Counter(x['group'] for x in rows))==doc['partitions'][scope]['sources']
 if scope=='lock':
  assert all(int(x['id'].split('-')[1])==u[0] and x['group']==u[1] and x['seen']==u[5] for x,u in zip(rows,z,strict=True))
 return rows
def latency(rows):
 import random
 rng=random.Random(140315)
 g=sorted(set(x['group'] for x in rows))
 out=[]
 for key in g:
  pool=[x for x in rows if x['group']==key]
  top=max(pool,key=lambda x:x['sec'])
  pool.remove(top);rng.shuffle(pool)
  out.extend([top]+pool[:35 if key=='magic' else 11])
 rng.shuffle(out)
 return out
def modelstamp(root):
 root=P(root)
 assert root.is_dir()
 keep=sorted(x for x in root.iterdir() if x.is_file() and x.suffix in ('.json','.safetensors','.jinja','.txt','.model'))
 assert any(x.suffix=='.safetensors' for x in keep)
 return {x.name:ac.digest(x) for x in keep}
def predicted(path,rows,mode):
 assert path.exists()
 want={x['id']:x for x in rows}
 done=set()
 for y in map(json.loads,path.open()):
  x=want[y['id']]
  assert all(x[k]==y[k] for k in x)
  assert y['mode']==mode and y['id'] not in done and type(y['hyp'])==str
  if mode=='single':assert y['elapsed'] is not None and y['elapsed']>0
  done.add(y['id'])
 assert done==set(want)
def bind(p,config):
 if p.exists():assert ac.read(p)==config
 else:ac.write(p,config)
def execute(model,rows,mode,out):
 # Pin warm-up to the already-used row, and avoid parsing unrelated validation lines.
 prev=ac.data
 warm=next(x for x in subset('dev1') if x['id']=='validation-4095')
 def warm_only(split):
  assert split=='validation'
  return iter([warm])
 ac.data=warm_only
 try:
  ac.execute(model,rows,mode,out)
 finally:ac.data=prev
 predicted(out,rows,mode)
def check():
 z,parts,doc=verified()
 assert len(subset('dev1'))==487
 assert len(latency(subset('dev1')))==108
 try:subset('lock')
 except AssertionError:pass
 else:raise ValueError('unexpected authorization')
 print('[GUARD] dev1 verified, absent freeze blocked',dict((k,len(w)) for k,w in parts.items()))
if __name__=='__main__':check()
