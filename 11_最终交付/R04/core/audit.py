from pathlib import Path
from collections import Counter
import json,re,sys
from rapidfuzz.distance import Levenshtein as L
D=Path(__file__).resolve().parent
sys.path.insert(0,str(D/'natural'))
from score import norm,filter_gold,testrow
def lines(p):return list(map(json.loads,open(p)))
def by(p):return {x['id']:x for x in lines(p)}
gold=by(D/'natural/gold.jsonl')
orig={}
for g in ['dev2','lock']:
 orig.update(by(D.parent/f'runs/R03_reg_{g}/v51_batch.jsonl'))
def evaluate():
 refs={}
 for i,g in gold.items():
  p=D/'natural.results'/(i+'.json')
  assert p.exists(),i
  z=json.load(open(p))
  t=norm(g['ref'])
  q={k:norm(re.sub(r'\[[^\]]*\]','',''.join(x[k] for x in z['segments']))) for k in ('old_hyp','f1_hyp','hyp','experiment','ctc')}
  if i in orig:q['orig']=norm(re.sub(r'\[[^\]]*\]','',orig[i]['hyp']))
  refs[i]=(t,q,z)
 out={}
 for label,fn in [('validation',lambda i:i.startswith('v')),('long',lambda i:i.startswith('l')),('ordinary',lambda i:not filter_gold(gold[i]))]:
  a={k:z for k,z in refs.items() if fn(k)}
  if not a:continue
  base=dict(n=len(a),chars=sum(len(t) for t,q,z in a.values()),partial=sum(not z['complete'] for t,q,z in a.values()))
  for k in ('old_hyp','f1_hyp','hyp','experiment','ctc','orig'):
   if not all(k in q for t,q,z in a.values()):continue
   h=Counter()
   for i,(t,q,z) in a.items():
    b=q['old_hyp'];u=q[k]
    h.update(err=L.distance(t,u),changed=b!=u,gain=L.distance(t,b)>L.distance(t,u),loss=L.distance(t,b)<L.distance(t,u),broke=(b==t and u!=t),exact=t==u,blank=not u)
    if k in ('hyp','old_hyp','f1_hyp'):h['alert']+=any('[' in s[k] for s in z['segments'])
    for kind,s in [('neg','不没无未别莫勿非甭'),('num','零一二三四五六七八九十百千万两0123456789')]:
     x,y=[Counter(c for c in r if c in s) for r in (t,u)]
     h[kind+'_miss']+=sum((x-y).values());h[kind+'_add']+=sum((y-x).values());h[kind+'_total']+=sum(x.values())
    if k=='orig':
     g=gold[i]
     h['hits']+=sum(testrow(g,u)['hits'].values())
     h['events']+=sum(filter_gold(g).values())
   base[k]=dict(h)
  out[label]=base
 notes=Counter();choices=[];changes=[]
 for i,(t,q,z) in refs.items():
  if q['old_hyp']!=q['hyp']:changes.append(i)
  for s in z['segments']:
   for n in s['notes']:
    w=n['target']
    hit=w in t
    source=n['source'].split(' · ')[0]
    notes[source]+=1;notes[source+'在稿']+=hit
    if w not in q['old_hyp']:
     notes['增补']+=1;notes['增补在稿']+=hit
    if source=='词级检测' and '/magic/' in gold[i]['audio']:
     choices.append([i,n['start'],n['end'],w,hit])
 out.update(notes=notes,changes=changes,clips=choices[:15])
 print(json.dumps(out,ensure_ascii=False))
 (D/'audit.json').write_text(json.dumps(out,ensure_ascii=False,indent=2))
if __name__=='__main__':evaluate()
