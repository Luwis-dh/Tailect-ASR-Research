"""Full post-run verification of signatures, ordered output identities and sealed scores.
No aggregation of user audio, texts or raw IDs into the digest catalog.
"""
from pathlib import Path
from intake8 import ROOT,in8,path8,bank8,sha_file
from run8 import immutable_hash
from freeze8 import verify
import os,json,sys,math,numpy as np
def audit(plan,sig,tasks):
 root=ROOT/'formal'/plan['label']
 results={};counts={}
 def claim(path):
  assert path.is_file() and not path.is_symlink() and path.resolve().is_relative_to(ROOT.resolve())
  k=str(path.relative_to(ROOT));s=sha_file(path)
  assert results.setdefault(k,s)==s
  return s
 def get(path):
  claim(path)
  return json.loads(path.read_text())
 for job,p,k in tasks:
  if p not in counts:counts[p]=[r['id'] for r in in8(p)]
  ids=counts[p]
  if job=='text':
   folder=root/p
   output=folder/(k+'.jsonl')
   v=get(folder/(k+'.summary.json'));who=get(folder/(k+'.identity'))
   spec=plan['models'][k]
   assert who==dict(run=sig,model=k,panel=p,spec=spec,query=sha_file(path8(p)),bank=sha_file(bank8(p,spec.get('role'))),limit=0)
   assert v['signature']==immutable_hash(p,who)
   assert v['outputs']==claim(output)
   assert (v['panel'],v['method'],v['n'])==(p,k,len(ids))
   ids2=[];bad=0;segments=0;seconds=0.;dt=0.
   with open(output) as stream:
    for l in stream:
     z=json.loads(l);ids2.append(z['id'])
     assert type(z['text'])==str and type(z['complete'])==bool
     bad+=not z['complete'];perf=z['perf'];segments+=perf['segments'];seconds+=perf['duration'];dt+=perf['time']
     if p in ['phone','natural','scarce']:assert 'segments' not in z
   assert ids2==ids and bad==v['incomplete'] and segments==v['segments']
   assert abs(v['compute']-dt)<.0001 and abs(v['seconds']-seconds)<.0001
  else:
   assert job=='hear'
   folder=root/'hear'/k/p
   v=get(folder/'completed.json')
   assert (v['group'],v['panel'],v['signature'],v['n'])==(k,p,sig,len(ids))
   claim(folder/'scope.sha')
   wanted={name+'.npz' for name,d in plan['sound'].items() if plan['sound'][d.get('source',name)]['family']==k}
   assert set(v['hashes'])==wanted
   for filename,h in v['hashes'].items():
    f=folder/filename;assert claim(f)==h
    with np.load(f,allow_pickle=False) as r:
     assert r['qid'].tolist()==list(map(str,ids))
     m=r['rid'].tolist()
     assert m and len(m)==len(set(m))
     for field in ('score','raw','t'):
      a=r[field];assert a.shape==(len(ids),len(m)) and np.isfinite(a).all()
 for t in plan['tables']:
  name=t['name'];folder=root/'tables'
  z=get(folder/(name+'.complete'));origin=get(folder/(name+'.origin'))
  assert z['signature']==sig==origin['signature'] and z['table']==t==origin['table']
  assert z['files'] and set(z['files'])==set(origin['paths'])
  from scorejob8 import dependencies
  assert z['inputs']==origin['inputs']==dependencies(plan,t)
  assert all(results.get(k)==h for k,h in z['inputs'].items())
  for k,h in z['files'].items():assert claim(ROOT/k)==h
 print('[EVIDENCE8]',len(results),'digests',len(tasks),'model runs',len(plan['tables']),'tables')
 return results
if __name__=='__main__':
 from orchestrate8 import validated
 sig=sys.argv[1]
 plan=verify(sig,full=True)
 out=audit(plan,sig,validated(plan)[0])
 header=json.load(open(ROOT/'formal'/plan['label']/'finished.json'))
 assert header['signature']==sig and header['evidence']==out
 print('[CONFIRMED8]',sig)
