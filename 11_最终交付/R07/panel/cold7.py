"""Capacity, no systems or new predictions. Only allowed training/validation audio."""
from pool7 import *
def cold():
 env=setup7()
 m,g,sp,learn,voice,full,tier=map(env.get,['m','g','sp','learn','voice','full','tier'])
 aud,_,_=vocab();aud.update({offset+i:r['audio'] for i,r in enumerate(rows(Path('../tiantai_ready_1214/validation.jsonl')),1)})
 frozen={z['origin'] for p in ('fresh','foil') for z in rows(D/(p+'.gold.jsonl'))}
 avoidpcm={m[i][3] for i in frozen};avoidt={m[i][4] for i in frozen};avoid=near_check(avoidt)
 nonphone={'magic','scene','luyin','douyin','ttrjs'}
 seed=[i for i,r in m.items() if r[1].startswith('yubao') and Path(aud[i]).parent.name in {'vocabulary','word'} and i not in learn and m[i][3] not in avoidpcm and len(m[i][4])>=1]
 info=defaultdict(list)
 for i in seed:info[m[i][4]].append(i)
 pool=[i for i in m if i not in frozen|learn and m[i][1] in nonphone and m[i][3] not in avoidpcm and len(m[i][4])>=4 and 1<=m[i][2]<=30 and 1<=len(m[i][4])/m[i][2]<=7.5]
 out={}
 scripts=[m[i][4] for i in learn]
 for w,ii in sorted(info.items()):
  count=sum(w in s for s in scripts)
  if count and len(w)==1:continue
  allidx=[i for i in pool if w in m[i][4] and m[i][4] not in avoidt]
  if len(w)==1:allidx=allidx[:200]
  ix=[i for i in allidx if not avoid(m[i][4])]
  def desc(ix):return dict(n=len(ix),unique=len({m[i][4] for i in ix}),person=len({g[i] for i in ix if i in sp}),nonmagic=sum(i not in sp for i in ix),novel=sum(g[i] not in voice for i in ix),val=sum(i>=offset for i in ix))
  known={k:desc([i for i in ix if tier.get(i,'history')==k]) for k in ['fresh','seen','r05','near','history']}
  fresh=[i for i in ix if tier.get(i) in ('fresh','seen')]
  out[w]=dict(seeds=len(ii),forms=Counter(Path(aud[i]).parent.name for i in ii),learn=count,all=desc(ix),strict=desc(fresh),by_tier=known,legacy_short=any(i in {key(z['id']) for z in rows(P/'short.gold.jsonl')} for i in ii))
  if not count:print('novel',w,len(ii),len(ix),len(fresh),out[w]['strict']['novel'],out[w]['strict']['person'],out[w]['strict']['nonmagic'],flush=True)
 print('summary',len(seed),len(info),len(out),Counter((len(k),v['learn']==0,v['strict']['n']>0) for k,v in out.items()))
 json7('cold7.json',out)
if __name__=='__main__':cold()
