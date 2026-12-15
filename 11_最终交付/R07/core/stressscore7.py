import json,sys,hashlib,re
from pathlib import Path
from collections import Counter
from rapidfuzz.distance import Levenshtein as L
import torch
R=Path('R07')
def rows(p):return list(map(json.loads,open(p)))
def norm(s):return ''.join(k for k in re.sub(r'\[.*?\]','',s) if k.isalnum())
def assess():
 g=rows(R/'panel/stress.gold.jsonl')
 res={}
 for k in ['V51','R07','veto','R74','veto74']:
  a=rows(R/('stress.'+k+'.jsonl'))
  assert len(a)==167 and [z['id'] for z in a]==[z['id'] for z in g]
  old=[norm(z['text']) for z in a];base=base if res else old
  c=Counter()
  for i,(t,v,x) in enumerate(zip(g,old,a)):
   c['n']+=1;c['chars']+=len(t['ref']);c['err']+=L.distance(t['ref'],v)
   c['changed']+=v!=base[i];c['target']+=t['target'] in v;c['added']+=t['target'] in v and t['target'] not in base[i]
   c['lure']+=t['lure'] in v;c['active']+=any(z['used'] for z in x['hits'])
   c[t['target']]+=t['target'] in v;c['extra_lost']+=t['lure'] in base[i] and t['lure'] not in v
   if x['hits'] and any(z['used'] for z in x['hits']):print(k,i,t['target'],t['lure'],[z['word'] for z in x['hits'] if z['used']])
  print(k,c);res[k]=dict(c)
 (R/'stress.json').write_text(json.dumps(res,ensure_ascii=False,indent=1))
def diag():
 z=torch.load(R/'cold.retrieval.pt',weights_only=True,map_location='cpu')
 items=[]
 for t in rows(R/'panel/cold.gold.jsonl'):
  if not t['positive']:continue
  r=z['events'][t['id']]
  for w in t['positive']:
   if w in norm(r['text']):continue
   s,gap,p,win,a=r['peak'][z['words'].index(w)]
   items.append(dict(word=w,delta=round(s-gap,3),prior=gap,ptr=round(p,4),audio=round(a,4),id=t['id']))
 print(items)
 (R/'missed.json').write_text(json.dumps(items,ensure_ascii=False,indent=1))
def warn(p):
 z=json.load(open(R/(p+'.comp.json')));g=rows(R/'panel'/(p+'.gold.jsonl'))
 src=R/(p+'.final.json')
 if not src.exists():src=R/(p+'.pre.json')
 dx=json.load(open(src))['models']['R07']['scan64']['changes']
 ix={y['id']:i for i,y in enumerate(g)}
 by={n:{ix[t] for t,a,b in dx[n] if a} for n in ['extended','extra']}
 flags={y['idx'] for y in z if y['old_rivals'] and y['old_rivals'][0]==y['best'][0] and y['best'][0][0]>=max(.8,.04+y['phrase'])}
 a=dict(n=len(flags),extra=len(flags&by['extra']),gain=len(flags&by['extended']),rows=sorted(flags));print(p,a)
 (R/(p+'.flags.json')).write_text(json.dumps(a,indent=1))
if __name__=='__main__':
 if 'stress' in sys.argv:assess();diag()
 if 'flags' in sys.argv:
  for p in ['fresh','foil']:warn(p)
