"""New R06 reserve for future alignment work. Deterministic selection on reference and past exposure only."""
from capacity import *
def create_reserve():
 meta,g,sp,r06,four,extra,old,r05,r03=setup()
 solo=set(json.load(open(P.parent/'solo.json')))
 native={'scene','luyin','douyin','ttrjs'}
 fresh={g[i] for i in r06};prior={g[i] for i in four}
 block=r06|four|extra|old|r05|r03
 text={meta[i][4] for i in block};pcm={meta[i][3] for i in block}
 check=near_check(text)
 # Reserve the first unique script and PCM under the capacity audit's ordering.
 candidate={}
 for i in sorted(set(meta)-block,key=lambda i:(g[i] in fresh,i<offset,i)):
  _,s,d,p,t,*_=meta[i]
  if s not in native|{'magic'} or d<1 or d>30 or len(t)<4 or not 1<=len(t)/d<=7.5:continue
  if p in pcm or t in text:continue
  pcm.add(p);text.add(t)
  if g[i] in fresh or (s=='magic' and (len(t)<12 or d<4)):continue
  if check(t):continue
  k=hits(t,SPECIAL|WORDS)
  w=set(u for u in k if valid(t,u))
  risk={u for u in solo if u in t and not valid(t,u)}
  f=hits(t,FOIL)
  kind='hard' if HARD.intersection(k) else 'foil' if f else 'other' if k else 'negative'
  candidate[i]=dict(words=k,solo=w&solo,risk=risk,hard=w&HARD,foils=f,kind=kind,magic=s=='magic')
 magic={i for i,z in candidate.items() if z['magic']}
 native=set(candidate)-magic
 assert (len(magic),len(native))==(6422,1493),(len(magic),len(native))
 pos={i for i,z in candidate.items() if z['solo']}
 hard={i for i,z in candidate.items() if z['hard']}
 assert (len(magic&pos),len(native&pos),len(magic&hard),len(native&hard))==(760,162,9,0)
 chosen={i:'other_solo' for i in native&pos}
 chosen.update({i:'magic_solo' if i in pos else 'magic_hard' for i in magic&hard})
 wc=Counter();ac=Counter();pairs=set()
 def register(i):
  wc.update(candidate[i]['solo']);ac[g[i]]+=1
  pairs.update((g[i],w) for w in candidate[i]['solo'])
 for i in magic&hard:register(i)
 pool=magic&pos-hard
 def rank(i):
  ws=candidate[i]['solo'];a=g[i]
  m=min(wc[w] for w in ws)
  return (m>0,ac[a]>=18,m,all((a,w) in pairs for w in ws),ac[a],-len(ws),h('r06wordreserve'+str(i)))
 while sum(c=='magic_solo' for c in chosen.values())<360:
  i=min(pool,key=rank);pool.remove(i);register(i);chosen[i]='magic_solo'
 assert len(wc)==52 and len(ac)==30,(len(wc),len(ac))
 # Keep additional distractors disjoint from valid solo hits and all hard surfaces.
 for sources,quotas in ((magic,(40,30)),(native,(13,37))):
  possible=sources-set(chosen)-pos
  for cls,target in zip(('foil','negative'),quotas):
   candidates={i for i in possible if candidate[i]['kind']==cls}
   print('control',len(sources),cls,len(candidates),flush=True)
   assert len(candidates)>=target
   ac2=Counter();rc=Counter();sc=Counter()
   for _ in range(target):
    def order(i):
     risk=candidate[i]['risk']
     return (not any(rc[r]==0 for r in risk),ac2[g[i]],sc[meta[i][1]],h('r06reserve'+str(i)))
    k=min(candidates,key=order)
    candidates.remove(k);ac2[g[k]]+=1;sc[meta[k][1]]+=1;rc.update(candidate[k]['risk'])
    chosen[k]='control_'+cls
 train_audio,_,_=vocab()
 val=rows(Path('../tiantai_ready_1214/validation.jsonl'))
 audio={**train_audio,**{offset+i:r['audio'] for i,r in enumerate(val,1)}}
 gold=[];inputs=[]
 for i in sorted(chosen,key=lambda i:h('sixreserved'+str(i))):
  z=candidate[i];_,s,d,p,t,*_=meta[i]
  idx='train-'+str(i) if i<offset else 'validation-'+str(i-offset)
  assert i not in block and g[i] not in fresh
  assert s!='magic' or i in sp
  gold.append(dict(id=idx,source=s,sec=d,ref=t,pcm=p,group=h(g[i])[:16],known=i in sp,kind=z['kind'],keywords=z['words'],foils=z['foils'],cohort=chosen[i]))
  inputs.append(dict(id=idx,audio=audio[i]))
 assert len({z['pcm'] for z in gold})==len({z['ref'] for z in gold})==len(gold)
 assert len({z['id'] for z in inputs})==len(inputs)
 assert all(g[i] in prior for i in chosen)
 def describe(gg):
  out=dict(n=len(gg),seconds=round(sum(z['sec'] for z in gg),3),source=Counter(z['source'] for z in gg),speakers_or_blocks=len(set(z['group'] for z in gg)),max_group=max(Counter(z['group'] for z in gg).values(),default=0),types=Counter(z['kind'] for z in gg),split=Counter(z['id'].split('-')[0] for z in gg))
  for name,words in [('solo',solo),('hard',HARD),('r05',WORDS)]:
   st,e=events(gg,['']*len(gg),'reserve',words,True,False)
   out[name]=dict(rows=len(set(j for j,w,t in e)),n=st['n'],excluded=st['excluded'],words=st['words'],freq={k:n[1] for k,n in st['perword'].items()})
  return out
 info=dict(full=describe(gold),cohort={k:describe([z for z in gold if z['cohort']==k]) for k in sorted(set(chosen.values()))},all_groups_contact_past_r06_panel=True,any_group_seen_r06_learn=False,files={},method_sha={n:sha(P/n) for n in ['capacity.py','reserve.py','score.py','score_reserve.py','make.py']})
 print('READY',len(gold),Counter(chosen.values()),[(k,info['full'][k]['n']) for k in ['solo','hard','r05']],flush=True)
 for name,content in [('reserve.gold.jsonl',gold),('reserve.inputs.jsonl',inputs)]:
  lines(name,content);info['files'][name]=sha(P/name)
 dump('reserve.json',info)
 print('sha256',info['files'],sha(P/'reserve.json'))
if __name__=='__main__':create_reserve()
