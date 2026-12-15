"""Preselect fresh and foil. No output of any system on these utterances is used."""
from lex7 import *
import soundfile as sf
def choose():
 env=setup7()
 m,g,sp,voice=map(env.get,['m','g','sp','voice'])
 raw=json.load(open(D/'match7.private.json'))
 acoustic={int(i):z for i,z in raw['picked'].items()}
 allids=env['pools']['fresh']+env['pools']['seen']
 valid_ids=set(allids)
 assert set(acoustic)<=valid_ids
 labels={}
 candidates=[]
 seen=dict(pcm=set(),text=set())
 for i in sorted(allids,key=lambda i:(i not in acoustic,env['tier'][i]!='fresh',m[i][1]=='magic',i<offset,h('r07audit'+str(i)))):
  _,s,d,p,t,*_=m[i]
  if p in seen['pcm'] or t in seen['text']:continue
  seen['pcm'].add(p);seen['text'].add(t)
  candidates.append(i)
  literal={w for w in SOLO if w in t}
  ws=pos(t) if literal else set()
  risk={w for w in literal if not valid(t,w)}
  labels[i]=dict(pos=ws,risk=risk,lit=literal,magic=s=='magic',probe=targets(t))
 plan={}
 def take(i,part,cohort,probe=None,lure=None):
  assert i not in plan
  plan[i]=dict(part=part,cohort=cohort,target=probe,lure=lure)
 for i,z in acoustic.items():
  assert not labels[i]['lit'] and i in candidates
  take(i,'foil','dtw',z['word'])
 count=Counter()
 actor=Counter()
 used=set()
 def reg(i):
  count.update(labels[i]['pos']);actor[g[i]]+=1
  used.update((g[i],w) for w in labels[i]['pos'])
 for i in candidates:
  if not labels[i]['pos']:continue
  if g[i] not in voice:take(i,'fresh','unseen');reg(i)
  elif not labels[i]['magic']:take(i,'fresh','nonmagic');reg(i)
 print('first',Counter(x['cohort'] for x in plan.values()),len(count),flush=True)
 options={i for i in candidates if i not in plan and labels[i]['pos']}
 tie={i:h('balanced7'+str(i)) for i in options}
 def rank(i):
  ws=labels[i]['pos']
  return (min(count[w] for w in ws),actor[g[i]]>=22,all((g[i],w) in used for w in ws),actor[g[i]],-len(ws),tie[i])
 for _ in range(min(len(options),1100)):
  i=min(options,key=rank);options.remove(i)
  take(i,'fresh','seen');reg(i)
 print('fresh',sum(count.values()),len(count),flush=True)
 # Targeted negatives include cases where a different registered word really occurs.
 game=defaultdict(list)
 for i in candidates:
  if i in plan:continue
  for w,lure in labels[i]['probe'].items():
   game[w].append((MAP[w].index(lure),g[i] in voice,h('ng7'+str(i)),i))
 for w in game:game[w].sort()
 for tag,lex,n in [('contrast',MIX,62),('neighbor',TEXT,5)]:
  per=Counter();by=Counter()
  for turn in range(n):
   for w in sorted(lex,key=lambda k:(len(game[k]),h('w7'+k))):
    possible=[(by[g[i],w]>=5,order,per[w,labels[i]['probe'][w]],seen,zz,i) for order,seen,zz,i in game[w] if i not in plan]
    if not possible:continue
    i=min(possible)[-1]
    lure=labels[i]['probe'][w]
    take(i,'foil',tag,w,lure)
    per[w,lure]+=1;by[g[i],w]+=1
  print(tag,sum(per.values()),len(set(w for w,l in per)),len(per),flush=True)
 # Ambiguous substrings such as 上学期 are kept separate from true word absence.
 by=Counter()
 pool=[i for i in candidates if i not in plan and labels[i]['risk']]
 for _ in range(min(104,len(pool))):
  i=min(pool,key=lambda i:(min(by[w] for w in labels[i]['risk']),g[i] in voice,h('rk7'+str(i))))
  w=min(labels[i]['risk'],key=lambda w:(by[w],w))
  take(i,'foil','sense',w,w);pool.remove(i);by[w]+=1
 print('sense',sum(by.values()),len(by),flush=True)
 # Controls do not contain any reference surface or conventional alias of a registered term.
 for magic in (True,False):
  clean=[]
  for i in candidates:
   if i in plan or labels[i]['magic']!=magic or labels[i]['lit'] or g[i] in voice:continue
   t=m[i][4]
   if any(present(t,w,True) for w in SOLO):continue
   clean.append(i)
  clean.sort(key=lambda i:h('none7'+str(i)))
  assert len(clean)>=160
  for j,i in enumerate(clean[:160]):take(i,'fresh' if j<96 else 'foil','control')
 # ID is a non-informative random ordering token. No transcript or prompt is sent to the classifier.
 audio,_,_=vocab()
 val=rows(Path('../tiantai_ready_1214/validation.jsonl'))
 audio.update({offset+i:r['audio'] for i,r in enumerate(val,1)})
 out={};allgold=[]
 for part in ['fresh','foil']:
  gold=[];inputs=[]
  for i,z in sorted(plan.items(),key=lambda row:h('r07mix'+str(row[0]))):
   if z['part']!=part:continue
   _,s,d,p,t,*_=m[i]
   assert t==norm(t),s
   x,sr=sf.read(audio[i],dtype='float32',always_2d=True)
   assert sr==16000 and x.shape[1]==1 and hashlib.sha256(str((sr,x.shape)).encode()+x.tobytes()).hexdigest()==p
   idx='p'+h('7U'+str(i))[:20]
   tag=labels[i]
   w=hits(t,SPECIAL|WORDS)
   fo=hits(t,FOIL)
   kind='hard' if HARD.intersection(w) else 'foil' if fo else 'other' if w else 'negative'
   if z['target'] and z['cohort']!='sense':assert not present(t,z['target'],True)
   gold.append(dict(id=idx,source=s,sec=d,pcm=p,ref=t,keywords=w,foils=fo,kind=kind,group=h(g[i])[:16],known=i in sp,seen_learn=g[i] in voice,in_prior=g[i] in env['prior'],split='validation' if i>=offset else 'train',origin=i,**z,positive=sorted(tag['pos']),risk=sorted(tag['risk']),literal=sorted(tag['lit']),acoustic=acoustic.get(i)))
   inputs.append(dict(id=idx,audio=audio[i]))
  assert all(i['id']==j['id'] for i,j in zip(gold,inputs,strict=True))
  allgold+=gold
  def desc(gg):
   wc=Counter(w for z in gg for w in z['positive'])
   return dict(n=len(gg),sec=round(sum(z['sec'] for z in gg),3),chars=sum(len(z['ref']) for z in gg),source=Counter(z['source'] for z in gg),split=Counter(z['split'] for z in gg),seen_learn=sum(z['seen_learn'] for z in gg),past_panel=sum(z['in_prior'] for z in gg),person=len({z['group'] for z in gg if z['known']}),blocks=len({z['group'] for z in gg if not z['known']}),targets=Counter(z['target'] for z in gg if z['target']),lures=Counter(z['target']+'←'+z['lure'] for z in gg if z['lure']),eligible=sum(wc.values()),words=len(wc),counts=wc,positive_rows=sum(bool(z['positive']) for z in gg),literal_rows=sum(bool(z['literal']) for z in gg),literal_pairs=sum(len(z['literal']) for z in gg),sense_risk=sum(len(z['risk']) for z in gg),ge12=sum(z['sec']>=4 and len(z['ref'])>=12 for z in gg))
  out[part]=dict(all=desc(gold),cohort={c:desc([z for z in gold if z['cohort']==c]) for c in sorted({z['cohort'] for z in gold})},files={})
  for n,v in [('gold',gold),('inputs',inputs)]:
   fn=f'{part}.{n}.jsonl'
   lines7(fn,v);out[part]['files'][fn]=sha(D/fn)
  json7(part+'.json',out[part])
  print(part,len(gold),round(out[part]['all']['sec']),out[part]['all']['eligible'],out[part]['all']['words'],Counter(z['cohort'] for z in gold),sha(D/(part+'.json')),flush=True)
 for attr in ('pcm','ref','id','origin'):assert len({z[attr] for z in allgold})==len(allgold)
 print('DONE',len(allgold),flush=True)
if __name__=='__main__':choose()
