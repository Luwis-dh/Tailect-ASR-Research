import sys
sys.path.insert(0,'R05/panel')
from create import *
def rows(file):return list(map(json.loads,open(D/file)))
audio,meta,q=vocab();sp=speakers(audio,meta)
groups={s:{sp[x['id']] for x in rows(s+'.gold.jsonl')} for s in ('dev','lock')}
used={x['id'] for s in ('dev','lock','freqdev','freq') for x in rows(s+'.gold.jsonl')}
used.update(int(x['id'][6:]) for x in rows('../mine/m0.jsonl') if str(x['id']).startswith('train-'))
used.update(map(int,open(D.parent/'train.ids')))
seen={meta[i][3] for i in used if i in meta}
done={meta[i][4] for i in used if i in meta}
words=[x['word'] for x in rows('lock.queries.jsonl')]
def valid(i):
 _,_,d,p,t,*_=meta[i]
 return p not in seen and t not in done and 6<=len(t) and 1.5<=d<=11 and 1.2<=len(t)/d<=7
def store(key,inds):
 lines(key+'.inputs.jsonl',[dict(id=i,audio=audio[i]) for i in inds])
 lines(key+'.answers.jsonl',[dict(id=i,words=[w for w in words if w in meta[i][4]],speaker=h(sp[i])[:16]) for i in inds])
 print(key,len(inds),len(set(sp[i] for i in inds)),sum(any(w in meta[i][4] for w in words) for i in inds))
pool=[];fresh=[]
for i in sorted(sp,key=lambda i:h('expansion'+str(i))):
 if sp[i] in groups['lock'] or not valid(i):continue
 if sp[i] in groups['dev']:continue
 if len(pool)>=4500:break
 pool.append(i);seen.add(meta[i][3]);done.add(meta[i][4])
store('vault',pool)
bank=[meta[i][4] for i in pool+list(used) if i in meta and any(w in meta[i][4] for w in words)]
cnt=Counter();absent=0
for i in sorted(sp,key=lambda i:h('unseen2'+str(i))):
 if sp[i] not in groups['dev'] or not valid(i):continue
 t=meta[i][4];w=[x for x in words if x in t]
 if w:
  if any(cnt[x]>=7 for x in w) or process.extractOne(t,bank,scorer=L.normalized_similarity,score_cutoff=.74):continue
  cnt.update(w);bank.append(t)
 elif absent>=900:continue
 else:absent+=1
 fresh.append(i);seen.add(meta[i][3]);done.add(t)
store('fresh',fresh)
print('words',len(cnt),'pairs',sum(cnt.values()))
