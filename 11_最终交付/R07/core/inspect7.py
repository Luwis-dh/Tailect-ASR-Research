"""Previously opened R06 only. Do not run with locked R07 data."""
import sys,json,numpy as np,re
from pathlib import Path
from collections import Counter
from rapidfuzz.distance import Levenshtein as L
R=Path(__file__).resolve().parent;O=R.parent/'R06'
sys.path.insert(0,str(O/'panel'))
from score import valid,present,norm
def rows(p):return [json.loads(l) for l in open(p)]
words=set(json.load(open(O/'solo.json')))
def audit(part,name,detail):
 path=R/(part+'.'+name+'.jsonl')
 if not path.is_file():return
 g=rows((R if part=='diag' else O)/'panel'/(part+'.gold.jsonl'))
 hyp=rows(path)
 if part=='diag':
  old=[dict(id=z['id'],text=z['old']) for z in g]
 else:old=rows(O/(part+'.V51.jsonl'))
 assert [z['id'] for z in g]==[z['id'] for z in old]==[z['id'] for z in hyp]
 ct=Counter()
 for i,(z,t,u) in enumerate(zip(g,old,hyp)):
  a,b,r=norm(t['text']),norm(u['text']),z['ref']
  ks=set(z.get('keywords',[z.get('word')]))&words
  changes=[]
  for w in ks:
   if not valid(r,w) or w not in r:continue
   p=present(a,w,True);q=present(b,w,True)
   ct['n']+=1;ct['v']+=p;ct['r']+=q
   if p!=q:
    ct['gain' if q else 'loss']+=1;changes.append(('+' if q else '-')+w)
  for w in sorted(words):
   if not present(r,w,True):
    ct['false']+=w in b;ct['basefp']+=w in a
    if (w in a)!=(w in b):
     ct['bad+' if w in b else 'bad-']+=1;changes.append(('!' if w in b else '~')+w)
  ct['orig']+=L.distance(a,r);ct['new']+=L.distance(b,r);ct['len']+=len(r)
  hits=[(y['word'],round(y['gap'],2)) for y in u['hits'] if y['used']]
  ct['rows']+=bool(hits);ct['act']+=len(hits);ct['edits']+=a!=b
  if detail and (changes or hits):
   print(part,z['id'],','.join(changes),hits,r[:45],a[:45],b[:45])
 print(part,name,dict(ct))
if __name__=='__main__':
 for mode in sys.argv[1:]:
  for part in ['dev','lock','diag','transfer','reserve','general']:audit(part,mode,True)
