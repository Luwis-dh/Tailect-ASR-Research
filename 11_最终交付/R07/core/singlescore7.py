"""Summarize single-audio consistency, explicitly condition selection on a batch intervention."""
from pathlib import Path
import sys,json,hashlib,collections
R=Path('R07');P=R/'panel';sys.path.insert(0,str(P.resolve()))
import score7 as s
import coldscore7 as c
def rows(f):return list(map(json.loads,open(f)))
def digest(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def one(k,p):
 a=[t for t in rows(R/('one.'+k+'.jsonl')) if t['part']==p]
 assert len(a)==len(set(t['id'] for t in a))==dict(fresh=103,foil=28,cold=250)[p]
 return a
def part(p):
 xs={k:one(k,p) for k in ('V51','R07')}
 ids=[x['id'] for x in xs['V51']]
 g=[x for x in rows(P/(p+'.gold.jsonl')) if x['id'] in ids]
 assert ids==[x['id'] for x in xs['R07']]==[x['id'] for x in g]
 plan=s.mk(g)
 res={};added={};sets={}
 for m in ['batch','one']:
  prev=None
  for k in ('V51','R07'):
   ys=xs[k] if m=='one' else [v for v in rows(R/(p+'.'+k+'.jsonl')) if v['id'] in ids]
   assert ids==[y['id'] for y in ys]
   h=s.this(g,plan,[s.norm(t['text']) for t in ys])
   if prev is None:prev=h
   t=collections.Counter()
   for x,b,z in zip(h,prev,g):
    t['n']+=1;t['chars']+=x['chars'];t['errors']+=x['err'];t['eligible']+=len(z['positive']) if 'positive' in z else len(plan[t['n']-1]['eligible'])
    for key in ['strict','extended','extra','targeted']:
     t[key]+=len(x[key]);t[key+'_gain']+=len(x[key]-b[key]);t[key+'_loss']+=len(b[key]-x[key])
     if k=='R07':added.setdefault((m,key),set()).update((z['id'],w) for w in x[key]-b[key])
   res[m+'_'+k]=dict(t)
   sets[m,k]={z['id']:x['extended'] for x,z in zip(h,g)}
 for key in ['extended','extra']:
  a=added['batch',key];b=added['one',key]
  res[key]=dict(kept=len(a&b),not_repeated=len(a-b),new=len(b-a),not_repeated_words=sorted(w for _,w in a-b),new_words=sorted(w for _,w in b-a))
 kinds={z['id']:z['cohort'] for z in g}
 detail=[]
 for name,w in sorted(added['batch','extended']):
  detail.append(dict(word=w,group=kinds[name],single_old=w in sets['one','V51'][name],single_new=w in sets['one','R07'][name]))
 res['individual_gains']=detail
 print(p,res)
 return res
def cold():
 g=rows(P/'cold.gold.jsonl')
 out={};prev=None
 for k in ['V51','only64','R07']:
  raw=one(k,'cold');hy=[c.norm(v['text']) for v in raw]
  assert [z['id'] for z in g]==[z['id'] for z in raw]
  h=c.labels(g,hy,c.COLD)
  if prev is None:prev=h
  q,d=c.table(g,prev,h,range(len(g)))
  words={w:[sum(w in z['expanded'] for z in h),sum(w in t['positive'] for t in g)] for w in sorted(c.COLD)}
  batch=rows(R/('cold.'+k+'.jsonl'))
  assert [z['id'] for z in g]==[z['id'] for z in batch]
  out[k]=dict(stats=q,words=words,different=sum(c.norm(y['text'])!=x for x,y in zip(hy,batch)),incomplete=sum(y['status']!='ok' for y in raw),changes=d)
  print('cold',k,q,words)
 return out
if __name__=='__main__':
 out={k:part(k) for k in ['fresh','foil']}
 if '--subset' not in sys.argv:
  out['cold']=cold()
  out['sha256']={f.name:digest(f) for f in [R/'one.V51.jsonl',R/'one.only64.jsonl',R/'one.R07.jsonl',R/'single7.py',R/'singlescore7.py',R/'active.json']}
  (R/'single.json').write_text(json.dumps(out,ensure_ascii=False,indent=1))
