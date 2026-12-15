"""Human review of any changed lexical events. Private and non-telephone."""
from pathlib import Path
import json,sys,re
R=Path('R07');O=Path('R06')
def rows(f):return list(map(json.loads,open(f)))
def window(t,w):
 i=t.find(w)
 return t if len(t)<29 else (t[:28] if i<0 else t[max(0,i-9):i+12])
def show(p):
 g=rows(R/'panel'/(p+'.gold.jsonl'));base=rows(R/(p+'.V51.jsonl'));r=rows(R/(p+'.R07.jsonl'))
 file=R/(p+'.final.json')
 if not file.exists():file=R/(p+'.pre.json')
 z=json.load(open(file))['models']['R07']['scan64']['changes']
 dx={}
 for typ in ['extended','extra']:
  for i,win,lose in z[typ]:
   for c,v in zip(('+','-') if typ=='extended' else ('!','~'),(win,lose)):
    for w in v:dx.setdefault(i,[]).append((c,w))
 for i,(t,v,q) in enumerate(zip(g,base,r)):
  if '110' in t['source'] or t['id'] not in dx:continue
  w=dx[t['id']][0][1];a=window(t['ref'],w)
  print(i,t['cohort'],''.join(k+w for k,w in dx[t['id']]),a,v['text'][:49],q['text'][:49])
if __name__=='__main__':show(sys.argv[1])
