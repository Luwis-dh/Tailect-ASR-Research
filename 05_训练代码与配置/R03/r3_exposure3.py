"""Audit exact manuscript exposure from completed updates. No inference or test access."""
from pathlib import Path as P
import json,sys,os,hashlib,re
import adapt
import r3_split as sp
ac=sp.ac
def trace(tag,step):
 meta=ac.read(ac.A/'train_private.json')
 adapt.DUR={r[0]:r[2] for r in meta}
 pool=[(i,) for i in map(int,(ac.A/'train.ids').read_text().split())]
 allowed={i for i, in pool}
 assert len(pool)==len(allowed)==125609 and len(meta)==129270
 adapt.FIXED_SIZE=32
 takes=adapt.sample_at(pool,0,3600*32,1214,{})
 lineage=ac.read(ac.C/'lineage.json')
 assert len(lineage)==480*32 and ac.read(ac.C/'config.json')['data']['parent']['step']==3600
 ids={i for i, in takes}|{i for x in lineage for i in x[:2]}
 assert len(ids)==116656 and ids<=allowed
 rec={};seen=set()
 while tag!='R02_C1':
  assert tag not in seen and re.fullmatch('R03_(E[0-9a-zA-Z_]+|F[012])',tag);seen.add(tag)
  path=P('runs')/tag
  config=ac.read(path/'config.json')
  c=config['data'];params=config['args']
  assert ac.digest(path/'schedule.json')==c['schedule'] and params['batch']*params['accum']==32
  arr=ac.read(path/'schedule.json');n=int(step)
  assert len(arr)==params['steps']*32 and 0<=n<=params['steps']
  adapt.DUR.update({-i-1:(sum(meta[j-1][2] for j in z[1])+sum(z[2])/1000)*100/z[3] for i,z in enumerate(arr)})
  chunks=adapt.sample_at([(-i-1,z[1]) for i,z in enumerate(arr)],0,n*32,params['seed'],{})
  actual={i for _,parts in chunks for i in parts}
  assert actual<=allowed
  if n==params['steps']:assert len(actual)==c['unique']
  ids|=actual
  rec[tag]=dict(step=n,unique=len(actual),sha256=sp.seal(sorted(actual)),schedule=c['schedule'])
  tag,step=c['parent'],c['pointer']['step']
 assert int(step)==480
 keys={meta[i-1][4] for i in ids}
 doc=dict(parent='R02_C1',parent_unique=116656,unique=len(ids),allowed=len(allowed),distinct_manuscripts=len(keys),
          schedule=rec,ids_sha256=sp.seal(sorted(ids)),lineage_sha256=ac.digest(ac.C/'lineage.json'),allow_hash=ac.digest(ac.A/'train.ids'),meta_hash=ac.digest(ac.A/'train_private.json'))
 return keys,doc
def annotate(eligible,tag,step):
 keys,d=trace(tag,step)
 z=ac.read(ac.A/'validation_private.json')
 flags={r['id']:z[int(r['id'].split('-')[1])-1][4] in keys for r in eligible}
 assert all(not flags[r['id']] or r['in_source_train'] for r in eligible)
 return flags,{**d,'in_manifest':sum(r['in_source_train'] for r in eligible),'exposed':sum(flags.values()),'flags_sha256':sp.seal(flags)}
if __name__=='__main__':
 assert __debug__
 for spec in sys.argv[1:]:
  tag,step=spec.split('@')
  _,doc=annotate(sp.subset('dev1'),tag,step)
  print('[DEV1]',tag,step,doc)
