"""Run the exact live three-model entry alongside independent, per-model recognition.
Only old development cases are admitted. Exact matches include state and times after
normalizing R07's historical reason names in a copy for the frozen scorers.
"""
from pathlib import Path
from intake8 import ROOT,in8,sha_file,assignment
from run8 import full_events
import sys,json,torch,numpy as np
sys.path.insert(0,str(ROOT))
from compare8 import Trio,CONFIG,engine
from earside8 import extra
from collections import Counter
def verify(tag,n=12):
 assert tag.isalnum() and 6<=n<=30
 folder=ROOT/'training/procedure'/tag/'cold'
 p=json.load(open(ROOT/'recipe.json'));version=p['decision']
 assert json.loads(CONFIG.read_text())==version
 specs=p['models']
 cfg=extra(assignment('cold'),'cold')
 data=in8('cold')[:n]
 torch.set_num_threads(2);torch.cuda.set_per_process_memory_fraction(.54)
 models=['V51','R07','R08']
 pred={}
 for k in models:
  dest=folder/(k+'.jsonl')
  assert sha_file(dest)==json.load(open(folder/(k+'.summary.json')))['outputs']
  pred[k]=[json.loads(l) for l in open(dest)];assert len(pred[k])==n
  assert json.load(open(folder/(k+'.identity')))['spec']==specs[k]
 app=Trio(cfg);counts=Counter()
 for i,q in enumerate(data):
  x=engine.read_audio(q['audio'])
  v=app.compare(x)
  assert v['release']==version['revision'] and v['policy_sha256']==sha_file(CONFIG)
  assert v['complete']==all(pred[k][i]['complete'] for k in models)
  for k,key in zip(models,['old_','r07_',''],strict=True):
   r=pred[k][i];assert r['id']==q['id']
   ref=[(a['start'],a['end'],a['hyp'],a['status']) for a in r['segments']]
   out=[(a['start'],a['end'],a[key+'hyp'],a[key+'status']) for a in v['segments']]
   counts[k+'_segments']+=len(out)
   counts[k+'_same_rows']+=ref==out
   if key!='old_':
    events=full_events(specs[k],v[key+'hits'])
    counts[k+'_events']+=len(events)
    counts[k+'_same_events']+=events==r.get('hits',[])
   if k=='R08':counts[k+'_exact_text']+=v['text']==r['text']
 logs=dict(n=n,counts=dict(counts),policy=sha_file(CONFIG),checksums={k:sha_file(folder/(k+'.jsonl')) for k in models},code=sha_file(__file__),peak=int(torch.cuda.max_memory_allocated()//1048576))
 print('[EQUIV8]',logs)
 for k in models:assert counts[k+'_same_rows']==n
 for k in models[1:]:assert counts[k+'_same_events']==n
 assert counts['R08_exact_text']==n
 path=folder/'equivalent8.json'
 if path.exists():assert json.load(open(path))['counts']==logs['counts']
 else:
  with open(path,'x')as f:json.dump(logs,f,sort_keys=True,indent=1)
if __name__=='__main__':verify(sys.argv[1])
