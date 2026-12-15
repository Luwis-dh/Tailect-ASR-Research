"""Explore a bounded second opinion before the prospective sessions.
The choice algorithm and the general-language guard never see an unopened input.
"""
from exam8 import *
from verdict8 import ALL,verdict,preclude
from combine8 import mark
from decision8 import decide,values
from trial8 import MASK,normalize,L
from collections import Counter
def experiment(channel,folder,reference,gate):
 out={};opt={};named={}
 for label in ('cold','proxy','meaning'):
  w=wordlist(label) if label!='meaning' else list(sorted({t['word'] for t in assignment(label).get('entries',[])}|set(MASK)))
  data=load_cache('v51','before','normal',label,openrule(gate))
  ref=source(label)[1] if label!='meaning' else [None]*len(data)
  read(data,'mentorReal',label)
  if label!='meaning':
   obs=np.load(ROOT/'training'/folder/label/(channel+'.npz'))
   assert obs['qid'].tolist()==[str(z['id']) for z in data]
   rid=obs['rid'].tolist();ind=[rid.index(t) for t in w]
   vals=obs['score'][:,ind];ts=obs['t'][:,ind]*13.
  total=blocked=extra=0;term=Counter()
  for i,r in enumerate(data):
   for a in r['parts']:
    if label!='meaning' and len(r['parts'])==1:mark(a,w,vals[i],ts[i])
    for z in a['offers']:
     if 'll' not in z:continue
     z['previous']=z['second'];z['reference']=reference
     z['permitted']=permitted(z,a,w)
     if not z['permitted']:continue
     total+=1;blocked+=preclude(z)
     if preclude(z) and grade(z,'credit')>=-.5:extra+=1
  named[label]=[total,blocked,extra]
  print('[CONTEXT]',label,total,blocked,extra)
  if label=='meaning':continue
  stats={}
  for m in ('normal','free','shift'):
   for k in (['manual']+list(ALL) if m=='normal' else ['assist','assistSoft']):
    for r in data:
     for a in r['parts']:
      for z in a['offers']:
       if 'll' not in z:continue
       z['second']={m:z['previous'][m]}
       z['decision']=values(z,'manual') if k=='manual' else verdict(z,k)
    for level in [-.75,-.5,-.25,0.]:
     q=select(data,w,ref,k,level)
     coverage=Counter()
     for r,truth in zip(data,ref):
      hyp=[];old=[];selected=set()
      for a in r['parts']:
       prev=a['original'];old.append(prev)
       if a.get('replay') or any('decision' in z and z['decision']>=level and z['permitted'] for z in a['offers']):
        y,hits=decide(a,w,a['seconds'],a['a'],'chosen',level,4.1,5.,True)
        selected.update(z['word'] for z in hits if z['used'])
       else:y=prev
       hyp.append(y)
      x=normalize(''.join(old));y=normalize(''.join(hyp));t=truth['ref']
      if x==y:continue
      for s in selected:
       coverage['direct_good' if s in t else 'direct_bad']+=1
       if s not in MASK:
        pre='bi' if len(s)==2 else 'other'
        coverage[pre+('_good' if s in t else '_bad')]+=1
        if s in t and L.distance(t,y)<L.distance(t,x):coverage['both']+=1
      if selected and all(s in t for s in selected):coverage['clean']+=1
     q.update(coverage)
     stats[m+'.'+k+str(level)]=q
  out[label]=stats
 for k in out['cold']:
  u=Counter();v=[]
  for name in out:
   a=Counter(out[name][k]);u.update(a)
   v.append([a[j] for j in ('good','gain','fp','lost','delta','worse','direct_good','direct_bad','bi_good','bi_bad')])
  opt[k]=round(u['good']-2*u['bad']-4*u['lost']+.4*u['types']-.25*u['delta']-.5*u['worse'],5)
  if k.endswith('-0.5'):print('[CHOICE]',k,opt[k],*v)
 return dict(metrics=out,objective=opt,veto=named)
if __name__=='__main__':
 os.umask(0o077)
 key,folder,channel,ref,gate=sys.argv[1:]
 z=experiment(channel,folder,float(ref),gate)
 z.update(aux=[folder,channel,ref,gate],script=[sha_file(__file__),sha_file(ROOT/'core/verdict8.py')])
 with (ROOT/'logs'/(key+'.json')).open('x') as f:json.dump(z,f,ensure_ascii=False,indent=1,allow_nan=False)

