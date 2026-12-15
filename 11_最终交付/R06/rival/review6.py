"""Read-only diagnostics. This is not the formal scorer."""
from pathlib import Path
from rapidfuzz.distance import Levenshtein as L
from collections import Counter
import json,sys,re
D=Path(__file__).resolve().parent
P=D.parent/'panel'
def clean(t):return ''.join(c.lower() for c in re.sub(r'\[[^\]]*\]','',t) if c.isalnum())
def rows(p):return list(map(json.loads,open(p)))
def audit():
 import hashlib
 schedule=D.parents[1]/'runs/R03_F1/schedule.json'
 s=json.load(open(schedule))
 e={z[1][0] for z in s if z[0]=='single'}
 raw={z[1][0] for z in s if z[0]=='single' and z[3]==100 and z[4]==0}
 other={i for z in s if z[0]!='single' for i in z[1]}
 report=dict(schedule=hashlib.sha256(schedule.read_bytes()).hexdigest(),single=len(e))
 for name in ['dev','lock','general']:
  arr=rows(P/(name+'.inputs.jsonl'))
  idx={int(z['id'][6:]) for z in arr if z['id'].startswith('train-')}
  report[name]=dict(n=len(arr),single_seen=len(e&idx),single_100_0=len(raw&idx),composed=len(other&idx))
 print(report)
 (D/'exposure6.json').write_text(json.dumps(report,indent=2))
def summarize(name,files):
 g=rows(P/(name+'.gold.jsonl'))
 vocab={w for r in g for w in r['keywords']}
 out={}
 for f in files:
  a={z['id']:clean(z['text']) for z in rows(f)}
  assert len(a)==len(g)
  c=Counter()
  for z in g:
   x,t=a[z['id']],clean(z['ref'])
   lev=L.distance(x,t)
   e=set(z['keywords']);p={w for w in vocab if w in x}
   for k in ['all',z['kind'],z['source']]:
    c[k+'.err']+=lev;c[k+'.chars']+=len(t);c[k+'.hit']+=len(e&p)
    c[k+'.n']+=len(e);c[k+'.extra']+=sum(w not in t for w in p)
    c[k+'.badlen']+=int(len(x)>len(t)*1.8+5)
  out[Path(f).name]=dict(c)
  print(Path(f).name,'err,chars,hit,n,extra,badlen')
  for k in ['all','hard','foil','negative','magic','scene','douyin','luyin','ttrjs']:
   print(k,[c[k+'.'+q] for q in ['err','chars','hit','n','extra','badlen']])
 (D/(name+'.unofficial.json')).write_text(json.dumps(out,indent=2))
if __name__=='__main__':
 if sys.argv[1]=='audit':audit()
 else:summarize(sys.argv[1],sys.argv[2:])
