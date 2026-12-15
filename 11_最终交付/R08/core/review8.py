"""Development-only replay of acceptance and review decisions. No queries from new panels."""
from trial8 import *
from probe8 import dest
from judgment8 import choose
from vote8 import evidence
from collections import Counter
def count(q,gold,words,threshold=1.45,show=0,decider=choose):
 c=Counter();types=Counter();details=[]
 for r,v in zip(q,gold,strict=True):
  assert r['id']==v['id']
  fixed,hits=decider(r,words,26.,threshold=threshold)
  x=normalize(r['original']);y=normalize(fixed);t=v['ref']
  gain=set(w for w in words if w in t and w in y and w not in x)
  wrong=set(w for w in words if w not in t and w in y and w not in x)
  loss=set(w for w in words if w in t and w in x and w not in y)
  kept=set(w for w in words if w in t and w in x)
  allmiss=set(w for w in words if w in t and w not in x)
  tags=set(z['word'] for z in hits if z['state'] in ('待听','保持原稿'))
  c['tagHit']+=len(tags&allmiss);c['tagFP']+=len(tags-allmiss);c['tagN']+=bool(tags)
  c['miss']+=len(allmiss);c['good']+=len(kept)
  c['gain']+=len(gain);c['fp']+=len(wrong);c['loss']+=len(loss)
  c['new']+=sum(w not in MASK for w in gain)
  c['heldfp']+=sum(w not in MASK for w in wrong)
  c['net']+=len(gain)-len(loss)
  if x!=y:
   c['n']+=1;d=L.distance(y,t)-L.distance(x,t)
   c['help']+=d<0;c['hurt']+=d>0;c['delta']+=d
   if show:
    h=next(h for h in hits if h['used'])
    z=next(z for z in r['offers'] if z['word']==h['word'] and z['old']==h['alternative'])
    details.append((int(bool(gain)),d,z['old'],z['word'],round(evidence(z,'all'),2),[round(z[k],2) for k in ['g1','a1','b1','c1','ll','txt','tRight']]))
 if show:print('[UPDATES]',sorted(details)[:show])
 return dict(c)
def analyze(v,tag,labels,extended=False):
 res={}
 for label in labels:
  q=rows(dest(v,label,tag));data,gold=source(label);w=wordlist(label)
  res[label]={}
  for thresh in ([.5,1,1.45,2.,2.5,3.,4.] if extended else [1.45]):
   a=count(q,gold,w,thresh,10 if thresh==1.45 and label in ['proxy','cold'] else 0)
   res[label][thresh]=a
   print('[CHECK]',label,thresh,a)
 return res
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('v');p.add_argument('tag')
 p.add_argument('labels',nargs='+');p.add_argument('--more',action='store_true')
 a=p.parse_args();res=analyze(a.v,a.tag,a.labels,a.more)

