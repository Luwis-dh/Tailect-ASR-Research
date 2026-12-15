from draw import *
from extra import Q
from rapidfuzz.distance import Levenshtein
from rapidfuzz import process
def main():
 a=json.load(open('runs/R02_audit/train_private.json'))
 b=json.load(open('runs/R02_audit/validation_private.json'))
 ids=set(map(int,(D.parent/'train.ids').read_text().split()))
 scope=set()
 for f in ('dev.gold','lock.gold','dev.alternate','lock.alternate','dev.queries','lock.queries'):
  scope.update(z['id'] for z in load(D.parent/'panel'/(f+'.jsonl')))
 refs=[a[i-1][4] for i in sorted(scope|ids)]
 hashes={a[i-1][3] for i in scope|ids}
 speakers={a[i-1][5] for i in ids}
 print('N',len(ids),len(scope))
 keep=[];allrows=[]
 for z in load(D/'m0.jsonl'):
  spl,num=z['id'].split('-')
  n=int(num)
  t=z['ref']
  z['banned']=spl=='train' and n in ids
  z['panel']=spl=='train' and n in scope
  z['dup']=z['pcm'] in hashes
  z['seen_sp']=(a if spl=='train' else b)[n-1][5] in speakers if z['src']=='magic' else None
  best=process.extractOne(t,refs+[u['ref'] for u in keep],scorer=Levenshtein.normalized_similarity)
  z['sim']=round(float(best[1]),4)
  z['near']=best[1]>=.80 or any(t in u for u in refs) and len(t)>=6
  z['short']=len(t)<6
  z['mode']='exclude' if any(z[k] for k in ('banned','panel','dup','near')) else 'short' if z['short'] else 'new'
  if z['mode']!='exclude':keep.append(z)
  allrows.append(z)
 print(collections.Counter(z['mode'] for z in allrows))
 print([(z['blind'],z['sim']) for z in allrows if z['mode']=='exclude'])
 assert not any(z['banned'] for z in allrows)
 save(D/'strata.jsonl',allrows)
 save(D/'inputs.jsonl',[dict(id=z['blind'],audio=z['audio']) for z in keep])
 print(sha((D/'inputs.jsonl').read_bytes()))
 print(collections.Counter((z['src'],z['seen_sp']) for z in keep))
if __name__=='__main__':main()
