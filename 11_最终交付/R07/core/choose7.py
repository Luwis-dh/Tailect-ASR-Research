from inspect7 import *
def stats(tag):
 c=Counter()
 for p in ['dev','lock']:
  pred=rows(R/(p+'.'+tag+'.jsonl'));gold=rows(O/'panel'/(p+'.gold.jsonl'))
  assert [x['id'] for x in pred]==[x['id'] for x in gold]
  for x,y in zip(pred,gold):
   h=norm(x['text']);r=y['ref']
   ks={w for w in words.intersection(y['keywords']) if valid(r,w)}
   c['ok']+=sum(present(h,w,True) for w in ks);c['n']+=len(ks)
   c['false']+=sum(w in h and not present(r,w,True) for w in words)
   c['edit']+=L.distance(r,h);c['chars']+=len(r);c['used']+=sum(e['used'] for e in x['hits'])
 return {**c,'cer':c['edit']/c['chars']}
if __name__=='__main__':
 out={tag:stats(tag) for tag in ['trialA','timedB','timedC']};print(out)
 for p in ['dev','lock']:
  a,b,g=[rows(f) for f in [R/(p+'.timedB.jsonl'),R/(p+'.timedC.jsonl'),O/'panel'/(p+'.gold.jsonl')]]
  for x,y,t in zip(a,b,g):
   if norm(x['text'])!=norm(y['text']):
    print(t['id'],t['ref'][:44],x['text'][:44],y['text'][:44])
 (R/'selection7.json').write_text(json.dumps(out,indent=2,ensure_ascii=False))
