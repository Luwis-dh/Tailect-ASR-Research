from general import *
Q=Path('runs/R03_partition')
def build():
 val=rows(Path('../tiantai_ready_1214/validation.jsonl'))
 m=json.load(open(V/'validation_private.json'))
 assert len(m)==len(val)==6234
 hist=rows(Path('R04/natural/gold.jsonl'))+rows(Path('R04/second.jsonl'))+rows(M/'m0.jsonl')
 historic={x['id'] for x in hist}
 for p in ('short','probe','memory'):historic.update(z['id'] for z in rows(P/f'{p}.inputs.jsonl'))
 blocked=set().union(*(set(map(int,open(Q/(part+'.ids')))) for part in ['dev1','dev2','used']))
 audio,train,q=vocab()
 sp=speakers(audio,train)
 allaudio={**audio,**{1000000+i:v['audio'] for i,v in enumerate(val,1)}}
 allsp=speakers(allaudio,{**train,**{z[0]+1000000:z for z in m}})
 learn={x['id'] for x in rows(P.parent/'learn.jsonl')}-{93063,82597,98279}
 trainsp={allsp[i] for i in train if i in allsp};learnsp={allsp[i] for i in learn if i in allsp}
 heldtext=set(z['ref'] for p in ['dev','lock','general'] for z in rows(P/f'{p}.gold.jsonl'))
 oldtext={x.get('ref') for x in hist};alltext=heldtext|oldtext
 seen={z[3] for z in train.values()};refs={z[4] for z in train.values()}
 query=[train[i][4] for i in learn]
 words=set(json.load(open(P.parent/'solo.json')))
 cand=[]
 for i,s,d,pcm,t,person,*_ in m:
  alias='validation-'+str(i)
  if i in blocked or alias in historic or d<.5 or d>24 or not t or pcm in seen or s.startswith('yubao') or t in alltext:continue
  w=hits(t,SPECIAL|WORDS);f=hits(t,FOIL)
  k='hard' if HARD.intersection(w) else 'foil' if f else 'other' if w else 'negative'
  actor=allsp.get(i+1000000)
  if not actor:actor=person if person and 'unknown' not in person and 'default' not in person else s+'unassigned'
  cand.append(dict(id=alias,source=s,sec=d,ref=t,pcm=pcm,group=h(actor)[:16],known=i+1000000 in allsp,seen_train=actor in trainsp,seen_learn=actor in learnsp,exact_train=t in refs,exact_learn=t in setq,keywords=w,foils=f,kind=k))
 print('candidates',len(cand),Counter(x['kind'] for x in cand),sum(not r['exact_train'] for r in cand))
 selected=[]
 def prioritize(x):
  return (not bool(x['keywords'] or x['foils']),x['exact_train'],x['exact_learn'],x['seen_learn'],x['source']=='magic',len(x['ref'])<3,h('six'+x['id']))
 for x in sorted(cand,key=prioritize):
  if x['pcm'] in seen or x['ref'] in heldtext:continue
  x['near_learn']=process.extractOne(x['ref'],query,scorer=L.normalized_similarity,score_cutoff=.8)!=None
  selected.append(x)
  heldtext.add(x['ref']);seen.add(x['pcm'])
  if len(selected)==600:break
 selected.sort(key=lambda z:h('p'+z['id']))
 items=[dict(id=z['id'],audio=val[int(z['id'][11:])-1]['audio']) for z in selected]
 assert all(z['audio']==val[int(z['id'].split('-')[1])-1]['audio'] for z in items)
 lines('transfer.gold.jsonl',selected);lines('transfer.inputs.jsonl',items)
 def brief(group):return dict(n=len(group),s=round(sum(z['sec'] for z in group),2),src=Counter(z['source'] for z in group),groups=Counter(z['kind'] for z in group),overlap={k:sum(z[k] for z in group) for k in ['exact_train','exact_learn','near_learn','seen_train','seen_learn','known']},solo=sum(len(words&set(z['keywords'])) for z in group),r05=sum(len(WORDS&set(z['keywords'])) for z in group))
 res=dict(full=brief(selected),novel=brief([z for z in selected if not z['exact_train'] and not z['near_learn']]),files={f:sha(P/f) for f in ['transfer.inputs.jsonl','transfer.gold.jsonl']})
 dump('transfer.json',res)
 print(res)
if __name__=='__main__':
 setq={z['ref'] for z in rows(P.parent/'learn.jsonl') if z['id'] not in (93063,82597,98279)}
 build()
