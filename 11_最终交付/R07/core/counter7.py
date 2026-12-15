"""Post-freeze stress test: defer all interventions in a recording.
These are paired abstention bounds for a dual comparison UI, not additional single-pass results.
"""
from pathlib import Path
import sys,json,math
from collections import Counter
R=Path('R07')
def rows(p):return list(map(json.loads,open(p)))
def calc(p):
 b=rows(R/(p+'.V51.jsonl'));r=rows(R/(p+'.R07.jsonl'))
 path=R/(p+'.final.json')
 if not path.exists():path=R/(p+'.pre.json')
 v=json.load(open(path))['models']['R07']['scan64']
 delta={k:{t:(len(x),len(y)) for t,x,y in changes} for k,changes in v['changes'].items()}
 out={}
 for name,f in [('unchanged',lambda z:False),('veto2',lambda z:z['gap']>math.log(2)),('veto4',lambda z:z['gap']>math.log(4)),('veto8',lambda z:z['gap']>math.log(8)),('veto12',lambda z:z['gap']>math.log(12)),('minimum90',lambda z:z['score']<.9),('minimum95',lambda z:z['score']<.95),('minimum98',lambda z:z['score']<.98),('minimum99',lambda z:z['score']<.99),('both',lambda z:z['gap']>math.log(4) or z['score']<.9)]:
  c=Counter()
  for x,y in zip(b,r,strict=True):
   assert x['id']==y['id']
   hits=[z for z in y['hits'] if z['used']]
   if any(map(f,hits)):c['veto']+=1;continue
   for k,d in delta.items():
    a,l=d.get(x['id'],(0,0));c[k+'_gain']+=a;c[k+'_loss']+=l
   c['kept']+=bool(hits)
  print(p,name,c['kept'],c['extended_gain'],c['extended_loss'],c['extra_gain'],c['targeted_gain'])
  out[name]=dict(c)
 return out
for p in sys.argv[1:]:
 (R/(p+'.risk.json')).write_text(json.dumps(calc(p),indent=1))
