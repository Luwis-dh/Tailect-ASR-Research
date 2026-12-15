from pathlib import Path
import sys,json
D=Path(__file__).resolve().parent
sys.path.insert(0,str(D/'panel'))
from score import *
def run():
 g=rows(P/'reserve.gold.jsonl')
 models={'V51':rows(D/'reserve.V51.jsonl')}
 for k in ['paired','absent','wrong']:models[k]=rows(D/('cue.'+k+'.jsonl'))
 assert all([x['id'] for x in a]==[z['id'] for z in g] for a in models.values())
 pos=[z['pos'] for z in models['paired']];neg=[z['neg'] for z in models['paired']]
 ix=[i for i,w in enumerate(pos) if w]
 result={}
 for name,a in models.items():
  hyp=[norm(z['text']) for z in a]
  good=[present(hyp[i],pos[i],True) for i in ix]
  fpos=[present(t,w,True) for t,w in zip(hyp,neg)]
  ed=[L.distance(t,z['ref']) for t,z in zip(hyp,g)]
  if name=='V51':old=good;fprev=fpos;edprev=ed
  per={w:[sum(y for i,y in zip(ix,good) if pos[i]==w),pos.count(w)] for w in sorted(set(pos)-{None})}
  words=[pos[i] for i in ix];sp=[g[i]['group'] for i in ix]
  stats=dict(n=len(ix),hits=sum(good),gains=sum(y and not b for y,b in zip(good,old)),loss=sum(b and not y for y,b in zip(good,old)),words=len(per),macro=round(sum(x/y for x,y in per.values())/len(per),5),false=sum(fpos),added=sum(y and not b for y,b in zip(fpos,fprev)),errors=sum(ed),target_errors=sum(ed[i] for i in ix),target_char=sum(len(g[i]['ref']) for i in ix),better=sum(x<y for x,y in zip(ed,edprev)),worse=sum(x>y for x,y in zip(ed,edprev)),incomplete=sum(z['status']!='ok' for z in a))
  print(name,stats)
  stats['perword']=per
  stats['word_ci']=bootstrap(words,old,good,np.ones(len(ix)),'target recall')
  stats['group_ci']=bootstrap(sp,old,good,np.ones(len(ix)),'target recall')
  stats['nonmagic']=[sum(y for i,y in zip(ix,good) if g[i]['source']!='magic'),sum(g[i]['source']!='magic' for i in ix)]
  stats['gain_examples']=[(g[i]['id'],pos[i]) for i,y,b in zip(ix,good,old) if y and not b]
  stats['loss_examples']=[(g[i]['id'],pos[i]) for i,y,b in zip(ix,good,old) if b and not y]
  result[name]=stats
 print('delta',result['paired']['word_ci'],result['paired']['group_ci'])
 with open(D/'cuestats.json','x') as f:json.dump(result,f,ensure_ascii=False,indent=1)
if __name__=='__main__':run()
